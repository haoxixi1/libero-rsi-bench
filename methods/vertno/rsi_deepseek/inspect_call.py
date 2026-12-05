"""Rebuild the bytes sent to DeepSeek or verify the complete developer-call archive. Offline."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "development"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def rebuild(row):
    directory = (ROOT / row["input"]).parent
    payload = json.loads((directory / "request-parts.json").read_bytes())
    user = payload["messages"][1]
    text = (directory / "input.txt").read_bytes().decode()
    if isinstance(user["content"], dict):
        if user["content"] != {"text_file": "input.txt"}:
            raise ValueError("Unexpected text reference")
        user["content"] = text
        image_parts = []
    else:
        parts = user["content"]
        if parts[0]["text"] != {"text_file": "input.txt"}:
            raise ValueError("Unexpected text reference")
        parts[0]["text"] = text
        image_parts = [p["image_url"] for p in parts if p.get("type") == "image_url"]
    receipt = json.loads((directory / "request-receipt.json").read_bytes())
    if len(image_parts) != int(row["images"]):
        raise ValueError("Image count differs from the indexed request")
    for view, expected in zip(image_parts, receipt.get("images", []), strict=True):
        ref = view["url"]
        if ref["name"] != expected["file"] or ref["sha256"] != expected["sha256"]:
            raise ValueError("Attachment order or name differs from the original request")
        image = (ROOT / "images" / (ref["sha256"] + ".png")).read_bytes()
        if digest(image) != ref["sha256"]:
            raise ValueError("Image checksum mismatch")
        view["url"] = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    provider_hash = receipt.get("wire_sha256") or receipt["request_sha256"]
    completion = json.loads((directory / "completion.json").read_bytes())
    reply = (ROOT / row["output"]).read_bytes()
    if "text" in completion:
        if reply != completion["text"].encode():
            raise ValueError("Response text differs from provider record")
    elif digest(reply) != completion["answer_sha256"]:
        raise ValueError("Response SHA-256 differs from provider record")
    if digest(data) != row["request_sha256"] or digest(data) != provider_hash:
        raise ValueError("Reconstructed input differs from the dispatch receipt")
    return data

def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("--call", metavar="VERSION/CALL", help="For example V8.1-RSI/rsi-01-long. Default: verify all calls.")
    par.add_argument("--output", type=Path, help="Write the reconstructed JSON for one call")
    args = par.parse_args()
    if args.output and not args.call:
        par.error("--output requires --call")
    with (ROOT / "calls.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.call:
        rows = [r for r in rows if r["version"] + "/" + r["call"] == args.call]
        if not rows:
            par.error("Unknown call; see development/calls.csv")
    for row in rows:
        raw = rebuild(row)
        if args.output:
            with args.output.open("xb") as f:
                f.write(raw)
    print(f"Verified {len(rows)} request/response pairs and {sum(int(r['images']) for r in rows)} image attachments.")

if __name__ == "__main__":
    main()

