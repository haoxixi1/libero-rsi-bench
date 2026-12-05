"""Bind the public perception identity to selected local file contents and inference settings."""
from dataclasses import dataclass
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import tempfile


def canonical(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def signature(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


@dataclass
class ProviderLock:
    content: dict
    paths: dict

    @property
    def fingerprint(self):
        return "sha256:" + hashlib.sha256(canonical(self.content)).hexdigest()

    def assert_current(self):
        for p, expected in self.paths.items():
            if signature(p) != expected:
                raise RuntimeError(f"Provider asset changed after startup: {p.name}. Restart and refreeze.")


def lock_files(files, settings, *, manifest=None, cache=None):
    """Hash bytes once per unchanged local file. A download manifest is an expected digest, never a cache."""
    catalog = {}
    if manifest is not None:
        manifest = Path(manifest).resolve(strict=True)
        for row in json.loads(manifest.read_text(encoding="utf8")):
            path = (manifest.parent / row["name"]).resolve()
            if not path.is_relative_to(manifest.parent) or row["algo"] not in ("sha256", "git-sha1"):
                raise ValueError("Invalid download catalog path or hash algorithm")
            expected = (row["algo"], row["digest"], row["size"])
            if path in catalog and catalog[path] != expected:
                raise ValueError("Conflicting entries in download catalog")
            catalog[path] = expected
    cache = Path(cache) if cache is not None else None
    known = {}
    if cache is not None and cache.exists():
        known = json.loads(cache.read_text(encoding="utf8"))
        if known.get("schema") != "air5023-local-digest-cache-v1":
            raise ValueError("Unexpected fingerprint cache format")
        known = known["files"]
    artifacts, states = {}, {}
    for role, original in sorted(files.items()):
        p = Path(original).resolve(strict=True)
        if not p.is_file():
            raise ValueError(f"Expected a file for {role}")
        stat = signature(p)
        expected = catalog.get(p)
        if expected and stat[2] != expected[2]:
            raise ValueError(f"Download size disagrees for {role}")
        git_needed = expected is not None and expected[0] == "git-sha1"
        saved = known.get(str(p), {})
        if (saved.get("stat") != stat or not saved.get("sha256") or git_needed and not saved.get("git-sha1")):
            sha = hashlib.sha256()
            blob = hashlib.sha1(f"blob {stat[2]}".encode() + bytes(1)) if git_needed else None
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(4*1024**2), b""):
                    sha.update(block)
                    if blob is not None:
                        blob.update(block)
            if signature(p) != stat:
                raise RuntimeError(f"Provider asset changed while hashing: {role}")
            saved = {"stat": stat, "sha256": sha.hexdigest(), "git-sha1": blob.hexdigest() if blob else None}
            known[str(p)] = saved
        if expected and saved[expected[0]] != expected[1]:
            raise ValueError(f"Download digest disagrees for {role}")
        artifacts[role] = {"sha256": saved["sha256"], "bytes": stat[2]}
        states[Path(original).absolute()] = stat
    if cache is not None:
        atomic_save(cache, {"schema": "air5023-local-digest-cache-v1", "files": known})
    return ProviderLock({"schema": "air5023-vision-lock-v1", "settings": settings, "artifacts": artifacts}, states)


def versions(names):
    out = {"python": platform.python_version()}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def production_lock(args, *, fp8_versions=None):
    here = Path(__file__).resolve().parent
    files = {"provider/"+p.name: p for p in here.iterdir() if p.name in
             {"vision.py", "vision_server.py", "vision_models.py", "vision_geometry.py",
              "vision_fingerprint.py", "identity.py", "identity_worker.py", "ocr.py", "grasp_geometry.py"}}
    def collect(role, root, names=None):
        folder = Path(root).resolve(strict=True)
        found = 0
        for p in folder.iterdir():
            if p.is_file() and (p.name in names if names is not None else
                                p.suffix in {".json", ".txt", ".safetensors", ".model", ".jinja"}):
                files[role+"/"+p.name] = p
                found += 1
        if not found:
            raise ValueError(f"No model files under {role}")
    if args.segmentation == "dino-sam2":
        collect("dino", args.dino)
        files["sam2/checkpoint"] = Path(args.sam2)
        # Hash the actual imported checkout, including the Hydra configuration used by build_sam2.
        spec = util.find_spec("sam2")
        if spec is None or not spec.submodule_search_locations:
            raise ValueError("Cannot resolve installed sam2 source")
        root = Path(next(iter(spec.submodule_search_locations)))
        for p in root.rglob("*"):
            if p.is_file() and (p.suffix in {".py", ".yaml", ".so", ".pyd"}):
                files["sam2/runtime/"+p.relative_to(root).as_posix()] = p
    else:
        files["sam31/checkpoint"] = Path(args.sam31_checkpoint)
        spec = util.find_spec("ultralytics")
        if spec is None or not spec.submodule_search_locations:
            raise ValueError("Cannot resolve installed ultralytics source")
        root = Path(next(iter(spec.submodule_search_locations)))
        for branch in ("models/sam", "nn/text_model", "engine/predictor.py"):
            source = root / branch
            candidates = [source] if source.is_file() else source.rglob("*.py")
            for p in candidates:
                files["sam31/runtime/"+p.relative_to(root).as_posix()] = p
        clip_spec = util.find_spec("clip")
        if not clip_spec or not clip_spec.submodule_search_locations:
            raise ValueError("The SAM3 semantic reader requires the preinstalled ultralytics/CLIP tokenizer")
        clip_root = Path(next(iter(clip_spec.submodule_search_locations)))
        for p in clip_root.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".gz"}:
                files["sam31/clip/"+p.relative_to(clip_root).as_posix()] = p
    for role, folder in [("ocr_det", args.ocr_det), ("ocr_rec", args.ocr_rec)]:
        collect(role, folder, {"inference.onnx", "inference.yml", "inference.json"})
    # OpenCV and OpenCV-contrib wheels can install different native code at the same cv2 path.
    cv_spec = util.find_spec("cv2")
    if cv_spec and cv_spec.submodule_search_locations:
        cv_root = Path(next(iter(cv_spec.submodule_search_locations)))
        for pattern in ("cv2*.so", "cv2*.pyd"):
            for binary in cv_root.glob(pattern):
                files["ocr/opencv/"+binary.name] = binary
    if args.fp8:
        collect("reader", args.fp8)
        reader = "qwen3-vl-fp8"
    elif args.llama_server:
        files.update({"reader/gguf": Path(args.gguf), "reader/mmproj": Path(args.mmproj),
                      "reader/llama-server": Path(args.llama_server)})
        root = Path(args.llama_server).resolve().parent
        for pattern in ("*ggml*.so*", "*llama*.so*", "*mtmd*.so*", "*.dll"):
            for p in root.glob(pattern):
                if p.is_file():
                    files["reader/linked/"+p.name] = p
        reader = "managed-llama-server"
    else:
        return None  # An externally managed process cannot attest which weights it actually loaded.
    pkgs = ["torch", "torchvision", "transformers", "accelerate", "numpy", "scipy", "pillow", "paddleocr",
            "paddlex", "onnxruntime", "triton", "hydra-core", "opencv-python", "opencv-contrib-python"]
    if args.segmentation == "sam3.1-still":
        pkgs += ["ultralytics", "clip"]
    settings = {"segmentation": args.segmentation, "device": args.device, "input_shape_hw": list(args.frame_shape),
                "box_threshold": args.box_threshold, "text_threshold": args.text_threshold, "reader": reader,
                "ocr_threads": args.ocr_threads, "gpu_layers": args.gpu_layers if args.llama_server else None,
                "resident_fp8": args.resident_fp8, "reader_environment": fp8_versions, "runtime": versions(pkgs)}
    if args.segmentation == "sam3.1-still":
        settings.update(sam31_parking=args.sam31_parking, retina_masks=True)
    lock = lock_files(files, settings, manifest=args.download_manifest, cache=args.hash_cache)
    for folder in (args.dino if args.segmentation == "dino-sam2" else None,
                   args.ocr_det, args.ocr_rec, args.fp8):
        if folder is not None:
            path = Path(folder).absolute()
            lock.paths[path] = signature(path)
    return lock
