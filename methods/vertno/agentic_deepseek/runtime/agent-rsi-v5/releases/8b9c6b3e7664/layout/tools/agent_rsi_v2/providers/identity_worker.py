"""Private stdio endpoint for an independent, entirely local Transformers FP8 environment."""
import argparse
import base64
from contextlib import redirect_stdout
import hashlib
from importlib import util
from io import BytesIO
import json
from pathlib import Path
import sys

from .vision_fingerprint import versions


def runtime():
    info = versions(["torch", "torchvision", "accelerate", "transformers", "triton", "pillow", "numpy"])
    spec = util.find_spec("transformers")
    if spec and spec.submodule_search_locations:
        root = Path(next(iter(spec.submodule_search_locations)))
        for f in ("quantizers/quantizer_finegrained_fp8.py", "integrations/finegrained_fp8.py"):
            path = root/f
            if path.exists():
                info[f] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", action="store_true")
    p.add_argument("--model")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.versions:
        print(json.dumps(runtime()), flush=True)
        return
    if not args.model:
        p.error("--model is required")
    from PIL import Image
    from .identity import Fp8Reader, IdentityReplyError
    reader = Fp8Reader(args.model, device=args.device, resident=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if len(line) > 8*1024**2 or len(req["pictures"]) != 2:
                raise ValueError("Expected exactly two bounded PNG inputs")
            pictures = []
            for encoded in req["pictures"]:
                with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
                    if image.format != "PNG" or max(image.size) > 4096:
                        raise ValueError("Unexpected reader image")
                    pictures.append(image.convert("RGB"))
            with redirect_stdout(sys.stderr):
                reply = reader.identify(pictures)
            out = {"reply": reply, "usage": reader.last_usage}
        except IdentityReplyError as exc:
            out = {"error": str(exc), "category": "invalid_reply", "usage": reader.last_usage}
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {exc}", "category": "worker_failed"}
        print(json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
