"""Single-worker inference server for the public fixed and wrist camera frames."""
import argparse
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import traceback
import uuid

import numpy as np

from .identity import Fp8Reader, LlamaReader, WorkerFp8Reader
from .ocr import PaddleText
from .vision import SceneService
from .vision_geometry import view_name
from .vision_models import DinoSam, Sam31Still
from .vision_fingerprint import atomic_save, production_lock


def unpack(raw, shape, dtype):
    if not isinstance(raw, str):
        raise ValueError("Expected a base64 array")
    blob = base64.b64decode(raw, validate=True)
    if len(blob) != int(np.prod(shape)) * np.dtype(dtype).itemsize:
        raise ValueError("Incorrect array byte count")
    return np.frombuffer(blob, dtype=dtype).reshape(shape)


def unpack_frame(payload):
    dims = payload["shape_hw"]
    if not isinstance(dims, list) or len(dims) != 2 or any(type(x) is not int or not 1 <= x <= 1024 for x in dims):
        raise ValueError("Invalid H x W array shape")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise ValueError("Invalid public step")
    view = view_name(payload["view"])
    shape = tuple(dims)
    depth = payload["depth_m"]
    return {"images": {view: unpack(payload["rgb"], shape+(3,), "u1")}, "step": payload["step"],
            "depth": {view: None if depth is None else unpack(depth, shape, "<f4")},
            "camera_intrinsics": {view: payload["K"]}, "camera_extrinsics": {view: payload["camera_to_world"]},
            "eef_pos": payload["eef_pos"],"eef_quat":payload.get("eef_quat")}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, scene, **kwargs):
        self.scene = scene
        super().__init__(*args, **kwargs)

    def log_message(self, fmt, *args):
        pass

    def reply(self, status, result):
        raw = json.dumps(result, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        try:
            if self.path == "/health":
                self.reply(200, self.scene.health())
            elif self.path == "/provider-lock" and self.scene.artifact_lock:
                health = self.scene.health()
                self.reply(200, {"provider_fingerprint": health["provider_fingerprint"],
                                 "lock": self.scene.artifact_lock.content})
            else:
                self.reply(404, {"error": "No attested provider lock at this endpoint"})
        except (OSError, RuntimeError) as exc:
            self.reply(503, {"error": str(exc)})

    def do_POST(self):
        if self.path not in ("/reset", "/analyze"):
            self.reply(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16*1024**2:
                raise ValueError("Invalid request size")
            p = json.loads(self.rfile.read(length))
            session = str(uuid.UUID(p["session"]))
            if self.path == "/reset":
                self.scene.reset(session)
                self.reply(200, {"reset": True})
            else:
                obs = unpack_frame(p)
                self.reply(200, self.scene.analyze(session, obs, p["queries"], view=p["view"]))
        except (KeyError, TypeError, ValueError) as exc:
            self.reply(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})


def make_server(scene, port):
    return HTTPServer(("127.0.0.1", port), partial(Handler, scene=scene))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18772)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frame-shape", type=int, nargs=2, default=(256, 256), metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--download-manifest", help="Optional downloader resource_manifest.json next to models/")
    p.add_argument("--hash-cache", help="Optional local cache keyed by inode, size and nanosecond file timestamps")
    p.add_argument("--provider-lock-out", help="Write the content lock and its SHA256 for independent pre-registration")
    p.add_argument("--expected-provider", help="Refuse to serve if any selected file or setting has changed")
    p.add_argument("--segmentation", choices=("sam3.1-still", "dino-sam2"), default="sam3.1-still")
    p.add_argument("--dino", help="Local MM-Grounding-DINO base or large Hugging Face directory")
    p.add_argument("--sam2", help="Local sam2.1_hiera_large.pt")
    p.add_argument("--sam2-root", help="An existing checkout of facebookresearch/sam2")
    p.add_argument("--sam31-checkpoint", help="Local authorized sam3.1_multiplex.pt for the V2 study")
    p.add_argument("--sam31-parking", choices=("auto", "reload"), default="auto",
                   help="Retain a pristine CPU model when host memory and the installed predictor permit")
    p.add_argument("--box-threshold", type=float, default=.25)
    p.add_argument("--text-threshold", type=float, default=.22)
    p.add_argument("--ocr-det", required=True, help="Local PP-OCRv6_medium_det ONNX directory with inference.yml")
    p.add_argument("--ocr-rec", required=True, help="Local PP-OCRv6_medium_rec ONNX directory with inference.yml")
    p.add_argument("--ocr-threads", type=int, default=2)
    p.add_argument("--llama-port", type=int, default=18773, help="Loopback llama-server port")
    readers = p.add_mutually_exclusive_group()
    readers.add_argument("--llama-server", help="Own and release this llama-server process between model stages")
    readers.add_argument("--fp8", help="Use a local Qwen3-VL-8B-Instruct-FP8 directory as the reader")
    p.add_argument("--fp8-python", help="Use a separate Transformers environment with Ada-compatible FP8 kernels")
    p.add_argument("--gguf")
    p.add_argument("--mmproj")
    p.add_argument("--gpu-layers", type=int, default=99, help="ngl passed to the managed llama-server")
    p.add_argument("--resident-fp8", action="store_true", help="Keep FP8 loaded with detection when memory permits")
    args = p.parse_args()
    if not 0 < args.box_threshold <= 1 or not 0 < args.text_threshold <= 1 or args.ocr_threads <= 0:
        p.error("Model thresholds must be in (0,1] and OCR thread count must be positive")
    if min(args.frame_shape) <= 0 or max(args.frame_shape) > 1024:
        p.error("Expected public frame dimensions in [1,1024]")
    if args.fp8_python and not args.fp8:
        p.error("--fp8-python needs --fp8")
    if args.llama_server and (not args.gguf or not args.mmproj):
        p.error("Managed llama-server needs --gguf and --mmproj")
    if args.segmentation == "dino-sam2":
        if not args.dino or not args.sam2:
            p.error("dino-sam2 needs --dino and --sam2")
        if args.sam2_root:
            sys.path.insert(0, str(Path(args.sam2_root).resolve(strict=True)))
    else:
        if not args.sam31_checkpoint:
            p.error("sam3.1-still needs --sam31-checkpoint")
    if args.fp8_python:
        reader = WorkerFp8Reader(args.fp8_python, args.fp8, device=args.device, resident=args.resident_fp8)
    elif args.fp8:
        reader = Fp8Reader(args.fp8, device=args.device, resident=args.resident_fp8)
    else:
        reader = LlamaReader(port=args.llama_port, server=args.llama_server, gguf=args.gguf,
                             mmproj=args.mmproj, gpu_layers=args.gpu_layers)
    lock = production_lock(args, fp8_versions=reader.environment() if args.fp8_python else None)
    if args.expected_provider and (lock is None or lock.fingerprint != args.expected_provider):
        p.error("Calculated fingerprint differs from --expected-provider")
    if args.provider_lock_out and lock is None:
        p.error("A provider lock needs controlled, local reader assets")
    if args.segmentation == "dino-sam2":
        backend = DinoSam(args.dino, args.sam2, device=args.device, box_threshold=args.box_threshold,
                          text_threshold=args.text_threshold)
    else:
        backend = Sam31Still(args.sam31_checkpoint, device=args.device, threshold=args.box_threshold,
                             parking=args.sam31_parking)
    service = SceneService(backend, reader, PaddleText(args.ocr_det, args.ocr_rec, threads=args.ocr_threads),
                           fingerprint=None, artifact_lock=lock, frame_shape=args.frame_shape)
    try:
        service.health()
        if args.provider_lock_out:
            dest = Path(args.provider_lock_out)
            value = {"provider_fingerprint": lock.fingerprint, "lock": lock.content}
            if dest.exists() and json.loads(dest.read_text(encoding="utf8")) != value:
                raise ValueError("An incompatible provider lock already exists at --provider-lock-out")
            if not dest.exists():
                atomic_save(dest, value)
        with make_server(service, args.port) as server:
            print(f"Ready on 127.0.0.1:{server.server_port} with {backend.name} {service.fingerprint}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.release()


if __name__ == "__main__":
    main()
