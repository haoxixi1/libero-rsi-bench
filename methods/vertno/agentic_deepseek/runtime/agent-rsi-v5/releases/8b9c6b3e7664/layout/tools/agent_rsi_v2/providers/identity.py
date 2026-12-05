"""Crop-based product identity. Annotated imagery and model replies never enter the course scorer."""
from __future__ import annotations

import base64
import hashlib
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import socket
import subprocess
from threading import Thread
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .vision_geometry import upright_box

PRODUCTS = ("alphabet soup", "tomato sauce", "milk")
PALETTE = ("#ffdc36", "#61e5db", "#ff72b7", "#9eaaff")
BOARD_GUIDE = "Second image links numbered boxes to upright crops with the same number and border colour. "
ZOOM_GUIDE = "The second image is a close-up of candidate 1. Read only the package inside the yellow outline. "
SCENE_GUIDE = "You are looking at a robot's single camera frame. First image is the unmarked upright scene. "
IDENTITY_RULES = (
    "Identify every numbered package independently. Copy only actual legible words or letters from "
    "THAT package. Never infer the text from the requested category, a carton shape or colour. "
    "Answer with JSON only, of the form "
    '{"items":[{"number":1,"product":"unknown","visible_words":"","graphic":""}]}. '
    'product must be one of "alphabet soup", "tomato sauce", "milk", "other", "unknown". '
    "Use unknown if the image is too small or contradictory. No item is required to match."
)
PROMPT = SCENE_GUIDE + BOARD_GUIDE + IDENTITY_RULES


def word_evidence(text):
    tokens = set(re.findall(r"[a-z]+", str(text).lower()))
    out = set()
    if "alphabet" in tokens or ("abc" in tokens and "soup" in tokens):
        out.add("alphabet soup")
    if {"tomato", "sauce"} <= tokens:
        out.add("tomato sauce")
    if "milk" in tokens:
        out.add("milk")
    return out


def interpret(raw, items, lines):
    by_number = {}
    for value in raw.get("items", []) if isinstance(raw, dict) else []:
        if not isinstance(value, dict) or type(value.get("number")) is not int:
            continue
        n = value["number"]
        if n in by_number:
            by_number[n] = None
        else:
            by_number[n] = value
    out = {}
    for number, item in enumerate(items, 1):
        value = by_number.get(number) or {}
        product = value.get("product")
        words = str(value.get("visible_words", ""))[:250]
        graphic = str(value.get("graphic", ""))[:250]
        ocr = lines[number-1]
        strong = " ".join(v["text"] for v in ocr if v["score"] >= 0.75)
        observed, independent = word_evidence(words), word_evidence(strong)
        reason = "insufficient_readable_evidence"
        accepted = None
        if len(independent | observed) > 1 or (independent and product in PRODUCTS and product not in independent):
            reason = "contradictory_readings"
        elif product in PRODUCTS and (product in observed or product in independent):
            if product in PRODUCTS[:2] and "can" not in item["categories"]:
                reason = "incompatible_container"
            else:
                accepted, reason = product, "corroborated_by_ocr" if product in independent else "distinctive_visible_words"
        out[item["id"]] = {"product": accepted, "reason": reason, "visible_words": words, "graphic": graphic,
                           "ocr": ocr, "model_category": product if product in (*PRODUCTS, "other", "unknown") else "unknown"}
    return out


def _upright_crop(rgb, obj):
    x0, y0, x1, y1 = obj["bbox"]
    raw = np.array(rgb[y0:y1, x0:x1, :][:, ::-1], copy=True)
    mask = obj["mask"][y0:y1, x0:x1][:, ::-1]
    raw[~mask] = 127
    return Image.fromarray(raw)


def appearance(rgb, item):
    """Exact crop and coarse appearance, independent of the arm and background outside this mask."""
    crop = _upright_crop(rgb, item)
    exact = (crop.size, hashlib.sha256(crop.tobytes()).digest())
    thumbnail = np.asarray(crop.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
    return exact, thumbnail


def make_cards(rgb, items):
    upright = Image.fromarray(np.ascontiguousarray(rgb[:, ::-1]))
    w, h = upright.size
    panel_w = 400
    panel_h = max(1, round(h*panel_w/w))
    board = Image.new("RGB", (panel_w, panel_h+((len(items)+1)//2)*140), "white")
    board.paste(upright.resize((panel_w, panel_h)), (0, 0))
    draw = ImageDraw.Draw(board)
    crops = []
    for pos, item in enumerate(items):
        color = PALETTE[pos]
        x0, y0, x1, y1 = upright_box(item["bbox"], w)
        frame = (max(0, int(x0*panel_w/w)-1), max(0, int(y0*panel_h/h)-1),
                 min(panel_w-1, int(x1*panel_w/w)), min(panel_h-1, int(y1*panel_h/h)))
        draw.rectangle(frame, outline=color, width=2)
        tag_x = min(panel_w-16, frame[0])
        tag_y = frame[1]-15 if frame[1] >= 15 else min(panel_h-15, frame[3]+1)
        draw.rectangle((tag_x, tag_y, tag_x+15, tag_y+14), fill=color)
        draw.text((tag_x+4, tag_y+1), str(pos+1), fill="black")
        left, top = (pos % 2)*200, panel_h+(pos//2)*140
        crop = _upright_crop(rgb, item)
        crops.append(crop)
        scaled = crop.resize((max(1,round(crop.width*min(190/crop.width,111/crop.height))),
                              max(1,round(crop.height*min(190/crop.width,111/crop.height)))), Image.Resampling.LANCZOS)
        board.paste(scaled, (left+(200-scaled.width)//2, top+24))
        draw.rectangle((left+1, top+1, left+198, top+138), outline=color, width=3)
        draw.text((left+8, top+6), "Candidate "+str(pos+1), fill="black")
    return [upright, board], crops


def gravity_ccw(quat):
    """Project world up into the horizontally corrected wrist image, in degrees."""
    if quat is None:
        return 0.
    q=np.asarray(quat,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>.02:
        raise ValueError("Invalid public wrist pose quaternion")
    r=Rotation.from_quat(q).as_matrix()
    u,v=r[2,1],-r[2,0]
    return float(np.rad2deg(np.arctan2(u,-v))) if np.hypot(u,v)>.15 else 0.


def single_package_images(rgb, item, *, package_mask=None, angle=0.):
    """Rotate the clean full image and mask together; trace the crop on their new pixel grid."""
    scene = Image.fromarray(np.ascontiguousarray(rgb[:, ::-1]))
    target=np.asarray(item["mask"],dtype=bool)
    pixels=np.array(rgb[:,::-1],copy=True)
    if package_mask is not None:
        pixels[(package_mask & ~target)[:,::-1]]=127
    clean=Image.fromarray(pixels)
    mask=Image.fromarray((target[:,::-1]*255).astype(np.uint8))
    if angle:
        clean=clean.rotate(angle,Image.Resampling.BICUBIC,expand=True,fillcolor=(127,127,127))
        mask=mask.rotate(angle,Image.Resampling.NEAREST,expand=True,fillcolor=0)
    box=mask.getbbox()
    if box is None:
        raise ValueError("Package crop needs a nonempty target mask")
    x0,y0,x1,y1=box
    pad_x, pad_y = max(2, round(.16*(x1-x0))), max(2, round(.16*(y1-y0)))
    bounds = (max(0,x0-pad_x), max(0,y0-pad_y), min(clean.width,x1+pad_x), min(clean.height,y1+pad_y))
    patch = clean.crop(bounds)
    scale = 384 / max(patch.size)
    zoom = patch.resize(tuple(max(1,round(side*scale)) for side in patch.size), Image.Resampling.LANCZOS)
    # This marker sits just outside the object's bounding box. When the object touches
    # the edge of the source image, omit that side instead of painting over its pixels.
    draw = ImageDraw.Draw(zoom)
    left,top = (round((x0-bounds[0])*scale)-2,round((y0-bounds[1])*scale)-2)
    right,bottom = (round((x1-bounds[0])*scale)+1,round((y1-bounds[1])*scale)+1)
    draw.rectangle((left, top, right, bottom), outline=PALETTE[0], width=2)
    ocr=Image.composite(clean.crop(box),Image.new("RGB",(x1-x0,y1-y0),(127,127,127)),mask.crop(box))
    return [scene, zoom], [ocr]


class IdentityReplyError(ValueError):
    """A model reply cannot be interpreted as product evidence."""


def parse_reply(text):
    if not isinstance(text, str):
        raise IdentityReplyError("Missing model text")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text.strip(), flags=re.I)
    try:
        val = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IdentityReplyError("Reader did not return JSON") from exc
    if not isinstance(val, dict) or not isinstance(val.get("items"), list):
        raise IdentityReplyError("Expected a JSON object with an items array")
    return val


def data_url(pil):
    stream = BytesIO()
    pil.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def numbered_format(count):
    if not 1 <= count <= len(PALETTE):
        raise ValueError("Expected one to four numbered crops")
    fields = {"number": {"type": "integer", "enum": list(range(1, count+1))},
              "product": {"type": "string", "enum": [*PRODUCTS, "other", "unknown"]},
              "visible_words": {"type": "string", "maxLength": 48},
              "graphic": {"type": "string", "maxLength": 36}}
    item = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    rows = {"type": "array", "items": item, "minItems": count, "maxItems": count}
    schema = {"type": "object", "properties": {"items": rows}, "required": ["items"], "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": "package_readings", "strict": True, "schema": schema}}


class LlamaReader:
    """Loopback only. Optional managed llama-server owns its own process and releases VRAM on demand."""
    keep_with_detector = False
    single_package = True

    def __init__(self, *, port, server=None, gguf=None, mmproj=None, gpu_layers=99, timeout=180):
        self.port, self.timeout = int(port), timeout
        self.child, self.argv = None, None
        self.host_weight_bytes = None
        if server is not None:
            if gguf is None or mmproj is None:
                raise ValueError("Managed llama-server needs both the selected GGUF and F16 mmproj")
            self.argv = [str(Path(server).resolve(strict=True)), "-m", str(Path(gguf).resolve(strict=True)),
                         "--mmproj", str(Path(mmproj).resolve(strict=True)), "--host", "127.0.0.1",
                         "--port", str(port), "-c", "4096", "-ngl", str(gpu_layers), "-np", "1", "--jinja"]
            self.host_weight_bytes = Path(gguf).stat().st_size + Path(mmproj).stat().st_size

    def exchange(self, method, path, data=None, timeout=None):
        c = HTTPConnection("127.0.0.1", self.port, timeout=timeout or self.timeout)
        try:
            c.request(method, path, body=None if data is None else json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
            res = c.getresponse()
            content = res.read(4*1024**2 + 1)
            if len(content) > 4*1024**2:
                raise RuntimeError("llama-server response too large")
            if res.status != 200:
                raise RuntimeError(f"llama-server HTTP {res.status}: "+content[:300].decode(errors="replace"))
            return json.loads(content)
        finally:
            c.close()

    def ready(self):
        if self.argv is None or self.child is not None and self.child.poll() is None:
            return
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError("Managed llama-server port is already owned by another process")
        self.child = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL)
        deadline = time.monotonic()+self.timeout
        while time.monotonic() < deadline and self.child.poll() is None:
            try:
                self.exchange("GET", "/health", timeout=2)
                return
            except (OSError, RuntimeError):
                time.sleep(0.5)
        self.release()
        raise RuntimeError("Managed llama-server did not become ready")

    def release(self):
        if self.child is not None:
            self.child.terminate()
            try:
                self.child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
            self.child = None

    def identify(self, pictures, *, candidate_count=None):
        self.last_usage = None
        self.ready()
        content = [{"type": "image_url", "image_url": {"url": data_url(im)}} for im in pictures]
        prompt = PROMPT
        if candidate_count is not None:
            if self.single_package and candidate_count == 1:
                prompt = SCENE_GUIDE + ZOOM_GUIDE + IDENTITY_RULES
            prompt += f" Return exactly {candidate_count} items in the order of their numbers, starting at 1."
        content.append({"type": "text", "text": prompt})
        reply = self.exchange("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 420,
            "response_format": numbered_format(candidate_count) if candidate_count is not None else {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False}})
        reported = reply.get("usage") or {}
        self.last_usage = {"provider": "llama.cpp"}
        for key in ("prompt_tokens", "completion_tokens"):
            count = reported.get(key)
            self.last_usage[key] = count if type(count) is int and count >= 0 else None
        choice = reply["choices"][0]
        if candidate_count is None:
            return parse_reply(choice["message"]["content"])
        self.last_usage.update(candidate_count=candidate_count, finish_reason=choice.get("finish_reason"),
                               format_valid=False)
        if choice.get("finish_reason") == "length":
            raise IdentityReplyError("Package reply was truncated")
        result = parse_reply(choice["message"]["content"])
        numbers = [row.get("number") for row in result["items"] if isinstance(row, dict)]
        if len(result["items"]) != candidate_count or any(type(n) is not int for n in numbers) or numbers != list(range(1, candidate_count+1)):
            raise IdentityReplyError("Package reply has missing, repeated or unordered numbers")
        self.last_usage["format_valid"] = True
        return result


class Fp8Reader:
    def __init__(self, directory, *, device="cuda:0", resident=False):
        self.folder = str(Path(directory).resolve(strict=True))
        self.host_weight_bytes = sum(p.stat().st_size for p in Path(self.folder).glob("*.safetensors"))
        self.device = device
        self.keep_with_detector = resident
        self.net = self.processor = None

    def release(self):
        if self.net is not None and not self.keep_with_detector:
            self.close()

    def close(self):
        if self.net is not None:
            import torch
            self.net = None
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

    def identify(self, pictures, *, candidate_count=None):
        self.last_usage = None
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.folder, local_files_only=True)
        if self.net is None:
            self.net = AutoModelForImageTextToText.from_pretrained(
                self.folder, local_files_only=True, dtype="auto", device_map={"": self.device},
                attn_implementation="sdpa").eval()
        contents = [{"type": "image", "image": im} for im in pictures] + [{"type": "text", "text": PROMPT}]
        prompt = self.processor.apply_chat_template([{"role": "user", "content": contents}],
                                                     tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[prompt], images=pictures, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            tokens = self.net.generate(**batch, do_sample=False, max_new_tokens=420)
        prompt_length = int(batch["input_ids"].shape[1])
        self.last_usage = {"provider": "transformers-fp8", "prompt_tokens": prompt_length,
                           "completion_tokens": int(tokens.shape[1])-prompt_length}
        text = self.processor.batch_decode(tokens[:, prompt_length:], skip_special_tokens=True)[0]
        return parse_reply(text)


class WorkerFp8Reader:
    """Serve just the FP8 reader in an independent local Python environment using anonymous pipes."""
    def __init__(self, python, folder, *, device="cuda:0", resident=False, timeout=240):
        # Keep the venv launcher path: resolving a symlink to its base Python loses venv packages.
        python = Path(python).absolute()
        if not python.is_file():
            raise FileNotFoundError(python)
        self.command = [str(python), "-B", "-m", "providers.identity_worker"]
        self.cwd = Path(__file__).resolve().parent.parent
        self.params = ["--model", str(Path(folder).resolve(strict=True)), "--device", device]
        self.host_weight_bytes = sum(p.stat().st_size for p in Path(folder).glob("*.safetensors"))
        self.env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        self.keep_with_detector, self.timeout = resident, timeout
        self.child = None

    def environment(self):
        reply = subprocess.run(self.command+["--versions"], cwd=self.cwd, env=self.env, text=True,
                               capture_output=True, timeout=30, check=True)
        return json.loads(reply.stdout)

    def release(self, force=False):
        if self.child is None or self.keep_with_detector and not force:
            return
        p, self.child = self.child, None
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        p.stdin.close()
        p.stdout.close()

    def close(self):
        self.release(force=True)

    def identify(self, pictures, *, candidate_count=None):
        self.last_usage = None
        if self.child is None:
            self.child = subprocess.Popen(self.command+self.params, cwd=self.cwd, env=self.env, text=True,
                                          encoding="utf8", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p = self.child
        message = json.dumps({"pictures": [data_url(im).split(",", 1)[1] for im in pictures]})
        q = Queue(maxsize=1)
        try:
            p.stdin.write(message+"\n")
            p.stdin.flush()
            Thread(target=lambda: q.put(p.stdout.readline(1024**2)), daemon=True).start()
            line = q.get(timeout=self.timeout)
            if not line.endswith("\n"):
                raise RuntimeError("FP8 worker exited or returned an incomplete message")
            value = json.loads(line)
            self.last_usage = value.get("usage")
            if "error" in value:
                if value.get("category") == "invalid_reply":
                    raise IdentityReplyError(value["error"])
                raise RuntimeError("FP8 worker: "+value["error"])
            return value["reply"]
        except Empty:
            self.release(force=True)
            raise TimeoutError("Local FP8 worker timed out") from None
        except (OSError, RuntimeError):
            self.release(force=True)
            raise


def inspect_packages(rgb, items, reader, ocr, usage=None, *, package_mask=None, angle=0.):
    decisions = {}
    single = getattr(reader, "single_package", False)
    per_call = 1 if single else len(PALETTE)
    for offset in range(0, len(items), per_call):
        group = items[offset:offset+per_call]
        pictures, crops = single_package_images(rgb, group[0],package_mask=package_mask,angle=angle) if single else make_cards(rgb, group)
        lines = []
        for crop in crops:
            scale = max(1, min(4, 256/max(crop.size)))
            resized = crop.resize(tuple(max(1, round(v*scale)) for v in crop.size), Image.Resampling.LANCZOS)
            lines.append(ocr.read(np.asarray(resized)))
        error = None
        try:
            reply = reader.identify(pictures, candidate_count=len(group))
        except IdentityReplyError as exc:
            error = str(exc)
            reply = {}
        if usage is not None and getattr(reader, "last_usage", None) is not None:
            usage.append(dict(reader.last_usage))
        batch = interpret(reply, group, lines)
        if single:
            item=group[0]
            batch[item["id"]].update(crop_gravity_ccw_deg=round(angle,3), adjacent_packages_masked=package_mask is not None)
        if error is not None:
            for row in batch.values():
                row.update(reason="invalid_reader_reply", reader_error=error)
        decisions.update(batch)
    return decisions

