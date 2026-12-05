"""Offline AutoDL runtime probes. No SAM, DINO or language-model weights are instantiated here."""
from argparse import ArgumentParser
import base64
import hashlib
from importlib import metadata
import inspect
import json
from pathlib import Path
import re
import resource
import time
from unittest.mock import patch

from .vision_fingerprint import atomic_save


def versions(names):
    return {k: metadata.version(k) for k in names}


def check_opencv(root):
    import cv2
    import numpy as np
    binary, = Path(cv2.__file__).resolve().parent.glob("cv2*.so")
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    encoded = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    dists = ("opencv-python", "opencv-contrib-python")
    matches = {}
    for name in dists:
        dist = metadata.distribution(name)
        entries = [f for f in dist.files or [] if dist.locate_file(f).resolve() == binary]
        matches[name] = len(entries) == 1 and entries[0].hash and entries[0].hash.value == encoded
    wheel_versions = versions(dists)
    guided_filter = callable(getattr(getattr(cv2, "ximgproc", None), "createGuidedFilter", None))
    rgb = np.array([[[0, 0, 255]]], dtype=np.uint8)
    native_color = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).ravel().tolist()
    passed = (all(v == "4.10.0.84" for v in wheel_versions.values()) and cv2.__version__ == "4.10.0"
              and matches["opencv-contrib-python"] and guided_filter and native_color == [255, 0, 0]
              and binary.is_relative_to(root/"runtime/vision"))
    return {"pass": bool(passed), "python_module": str(cv2.__file__), "binary": str(binary),
            "binary_sha256": digest.hex(), "wheel_record_matches": matches, "versions": wheel_versions,
            "runtime_version": cv2.__version__, "has_ximgproc_guided_filter": guided_filter,
            "native_conversion_result": native_color}


def check_imports(root):
    import clip
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, MMGroundingDinoConfig
    from ultralytics.models.sam import SAM3SemanticPredictor
    from ultralytics.models.sam.build_sam3 import _load_checkpoint

    tokenizer = clip.simple_tokenizer.SimpleTokenizer()
    if not callable(tokenizer):
        raise RuntimeError("The locally installed CLIP tokenizer is not callable by SAM3")
    cls = AutoModelForZeroShotObjectDetection._model_mapping[MMGroundingDinoConfig]
    local = {}
    for model in ("mm_grounding_dino_base_all", "mm_grounding_dino_large_all"):
        path = root/"models/openmmlab-community"/model
        if (path/"config.json").is_file():
            cfg = AutoConfig.from_pretrained(str(path), local_files_only=True)
            local[model] = AutoModelForZeroShotObjectDetection._model_mapping[type(cfg)].__name__
    return {"versions": versions(("torch","torchvision","transformers","ultralytics","paddleocr","paddlex","onnxruntime")),
            "sam3_predictor": SAM3SemanticPredictor.__qualname__, "sam2_builder": build_sam2.__qualname__,
            "sam2_predictor": SAM2ImagePredictor.__qualname__, "mm_grounding_dino": cls.__name__,
            "local_dino_configs": local, "clip_module": str(Path(clip.__file__).resolve()),
            "clip_tokenizer_ids": tokenizer.encode("drawer handle"),
            "sam31_loader_source_sha256": hashlib.sha256(inspect.getsource(_load_checkpoint).encode()).hexdigest()}


def check_ocr(root):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw, ImageFont
    from .ocr import PaddleText
    source = root/"models/PaddlePaddle"
    det, rec = (source/("PP-OCRv6_medium_"+stage+"_onnx") for stage in ("det", "rec"))
    phrase = "TOMATO SAUCE"
    image = Image.new("RGB", (320, 88), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    draw = ImageDraw.Draw(image)
    draw.text((16, 18), phrase, fill="black", font=font)
    original = ort.InferenceSession.__init__
    sessions = []
    def track(session, model, *args, **kwargs):
        original(session, model, *args, **kwargs)
        sessions.append({"model": str(Path(model).parent.name) if isinstance(model, (str, Path)) else "bytes",
                         "providers": session.get_providers()})
    with patch.object(ort.InferenceSession, "__init__", track):
        engine = PaddleText(det, rec, threads=1)
        lines = engine.read(np.asarray(image))
    actual = re.sub(r"[^A-Z]", "", " ".join(row["text"].upper() for row in lines))
    passed = (actual == phrase.replace(" ", "") and len(sessions) >= 2
              and all(row["providers"] == ["CPUExecutionProvider"] for row in sessions))
    return {"pass": passed, "synthetic_phrase": phrase, "image_hw": [image.height, image.width],
            "observed_lines": lines, "session_providers": sessions,
            "versions": versions(("paddleocr","paddlex","onnxruntime","numpy","pillow"))}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("imports","ocr","opencv"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path)
    args = p.parse_args()
    started = time.perf_counter()
    data = {"pass": False}
    try:
        data = {"imports": check_imports, "ocr": check_ocr, "opencv": check_opencv}[args.stage](args.root)
        data.setdefault("pass", True)
    except Exception as exc:
        data = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        # Linux reports ru_maxrss in KiB. Separate processes keep OCR/model import peaks distinguishable.
        data.update(stage=args.stage, seconds=round(time.perf_counter()-started, 3),
                    max_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))
        atomic_save(args.receipt, data)
        print(json.dumps(data, ensure_ascii=True), flush=True)
    if not data["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
