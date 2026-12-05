"""Replaceable grounded-mask providers. Model imports happen only in the inference process."""
from __future__ import annotations

import hashlib
from copy import deepcopy
import gc
from inspect import signature
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image


def bbox_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    common = max(0, right-left) * max(0, bottom-top)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common
    return common / max(1.0, union)


def match_label(label, concepts):
    s = str(label).strip().lower().strip(".").removeprefix("a ").removeprefix("an ")
    if s in concepts:
        return s
    tokens = set(re.findall(r"[a-z]+", s)) - {"a", "an", "the"}
    # The token decoder occasionally emits both a class and its superclass, e.g. "bowl black bowl".
    complete = [name for name in concepts if tokens == set(name.split())]
    if len(complete) == 1:
        return complete[0]
    # A partial noun cannot certify a modifier (e.g. "bowl" does not certify "black bowl").
    aliases = {"handle": "drawer handle", "finger": "gripper finger", "fingers": "gripper finger",
               "handles": "drawer handle", "white ramekin": "ramekin", "cans": "can", "cartons": "carton",
               "bowls": "bowl", "black bowls": "black bowl", "gripper fingers": "gripper finger"}
    return aliases.get(s) if aliases.get(s) in concepts else None


def cgroup_headroom(limit, used, stat):
    """Credit only clean inactive file pages, following the Docker cgroup working-set definition."""
    inactive = stat.get("total_inactive_file", stat.get("inactive_file", 0))
    dirty = stat.get("total_dirty", stat.get("file_dirty", stat.get("dirty", 0)))
    writeback = stat.get("total_writeback", stat.get("file_writeback", stat.get("writeback", 0)))
    reclaimable = max(0, inactive-dirty-writeback)
    return max(0, min(limit, limit-used+reclaimable))


class DinoSam:
    name = "mm-grounding-dino+sam2.1"

    def __init__(self, dino_dir, sam_path, *, device="cuda:0", box_threshold=0.25,
                 text_threshold=0.22, box_cap=64):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch, self.device = torch, device
        self.box_threshold, self.text_threshold, self.box_cap = box_threshold, text_threshold, box_cap
        folder = str(Path(dino_dir).resolve(strict=True))
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(folder, local_files_only=True).eval()
        self.sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                             str(Path(sam_path).resolve(strict=True)), device="cpu").eval()
        self.predictor = SAM2ImagePredictor(self.sam)
        self.frame_key = None
        self.resident = False

    def release(self):
        if self.resident:
            self.predictor.reset_predictor()
            self.frame_key = None
            self.dino.to("cpu")
            self.sam.to("cpu")
            self.resident = False
            if self.device.startswith("cuda"):
                self.torch.cuda.empty_cache()

    def propose(self, public_rgb, concepts):
        if not concepts:
            return []
        if not self.resident:
            self.dino.to(self.device)
            self.sam.to(self.device)
            self.resident = True
        # Both models see upright RGB. All outputs are restored to the benchmark grid.
        rgb = np.ascontiguousarray(public_rgb[:, ::-1])
        image = Image.fromarray(rgb)
        h, w = rgb.shape[:2]
        with self.torch.inference_mode():
            inputs = self.processor(images=image, text=[list(concepts)], return_tensors="pt").to(self.device)
            out = self.dino(**inputs)
            decoded = self.processor.post_process_grounded_object_detection(
                out, threshold=self.box_threshold, text_threshold=self.text_threshold,
                target_sizes=[(h, w)])[0]
            labels = decoded.get("text_labels")
            if labels is None:
                labels = decoded["labels"]
            choices = []
            for raw, score, label in zip(decoded["boxes"].tolist(), decoded["scores"].tolist(), labels):
                name = match_label(label, concepts)
                box = np.clip(raw, [0, 0, 0, 0], [w, h, w, h]).tolist()
                if name and box[2] > box[0] and box[3] > box[1]:
                    choices.append((float(score), name, box))
            kept = []
            for choice in sorted(choices, key=lambda p: -p[0]):
                score, name, box = choice
                if not any(name == other[1] and bbox_iou(box, other[2]) > 0.85 for other in kept):
                    kept.append(choice)
            if not kept:
                return []
            if len(kept) > self.box_cap:
                raise ValueError(f"{len(kept)} unique proposals exceed configured single-frame limit {self.box_cap}")
            key = (rgb.shape, hashlib.sha256(rgb).digest())
            if key != self.frame_key:
                self.predictor.set_image(rgb)
                self.frame_key = key
            masks, quality, _ = self.predictor.predict(
                box=np.asarray([v[2] for v in kept], dtype=np.float32), multimask_output=False)
        # SAM squeezes the batch dimension when N=1; exactly one mask per submitted box.
        masks = np.asarray(masks).reshape(len(kept), h, w).astype(bool)
        results = []
        for (det_score, name, box), full, seg_score in zip(kept, masks, np.asarray(quality).reshape(-1)):
            x0, y0 = np.floor(box[:2]).astype(int)
            x1, y1 = np.ceil(box[2:]).astype(int)
            area = int(full.sum())
            # E.g. a handle box must not turn into the whole cabinet.
            if area < 3 or np.count_nonzero(full[y0:y1, x0:x1]) < 0.5*area:
                continue
            results.append({"label": name, "mask": np.ascontiguousarray(full[:, ::-1]),
                            "score": float(det_score*np.clip(seg_score, 0, 1))})
        return results


class Sam31Still:
    """Optional single-image semantic predictor; never substitutes the video's static wrist extrinsics."""
    name = "sam3.1-still-ultralytics"

    def __init__(self, checkpoint, *, device="cuda:0", threshold=0.25, parking="auto"):
        # Supply a local approved checkpoint. The exact name selects the multiplex loader.
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        if self.checkpoint.name != "sam3.1_multiplex.pt":
            raise ValueError("Expected local sam3.1_multiplex.pt")
        self.device, self.threshold = device, threshold
        self.predictor = None
        self.frame_key = None
        self.parking = parking
        self.cpu_template = None
        self.parking_unavailable = None
        self.transitions = []

    def take_transitions(self):
        events, self.transitions = self.transitions, []
        return events

    @staticmethod
    def _host_available():
        try:
            import psutil
            available = psutil.virtual_memory().available
        except ImportError:
            try:
                available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (ValueError, AttributeError, OSError):
                return 0
        # Host MemAvailable can be substantially larger than the container's own allowance.
        for limit_path, used_path in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                      ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                                       "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
            try:
                limit, used = Path(limit_path).read_text().strip(), int(Path(used_path).read_text())
                if limit != "max":
                    try:
                        rows = (row.split() for row in Path(used_path).with_name("memory.stat").read_text().splitlines())
                        stat = {name: int(value) for name, value in rows}
                    except (OSError, ValueError):
                        stat = {}
                    available = min(available, cgroup_headroom(int(limit), used, stat))
            except (OSError, ValueError):
                continue
        return int(available)

    def _cuda_bytes(self):
        if not self.device.startswith("cuda"):
            return None
        import torch
        torch.cuda.synchronize(self.device)
        return torch.cuda.memory_allocated(self.device)

    def _activate(self, predictor):
        started = time.perf_counter()
        prefer_cpu = self.parking == "auto" and self.device.startswith("cuda")
        try:
            supports_prebuilt = callable(getattr(predictor, "get_model", None)) and (
                "model" in signature(predictor.setup_model).parameters)
        except (ValueError, TypeError, AttributeError):
            supports_prebuilt = False
        if prefer_cpu and not supports_prebuilt:
            self.parking_unavailable = "predictor_does_not_accept_prebuilt_model"
        park = prefer_cpu and self.parking_unavailable is None
        load_s = None
        reason = self.parking_unavailable
        if not park:
            if supports_prebuilt:
                model = predictor.get_model()
                load_s = time.perf_counter()-started
                predictor.setup_model(model=model, verbose=False)
            else:
                predictor.setup_model()
            source = "checkpoint"
        else:
            # Keep the original CPU module pristine. No image, text embedding, normalization tensor or
            # positional cache from a running GPU predictor can then stay alive through a reader turn.
            fresh = self.cpu_template is None
            if fresh:
                before = self._cuda_bytes()
                self.cpu_template = predictor.get_model()
                load_s = time.perf_counter()-started
                if self._cuda_bytes() != before:
                    reason = "builder_retained_accelerator_storage"
            template = self.cpu_template
            tensors = (*template.parameters(), *template.buffers())
            nbytes = sum(t.numel()*t.element_size() for t in tensors)
            if any(t.device.type != "cpu" for t in tensors):
                reason = "builder_returned_non_cpu_tensors"
            if not reason and self._host_available() < int(nbytes*1.25) + 1024**3:
                reason = "insufficient_host_headroom_for_working_copy"
            work = None
            if not reason:
                try:
                    work = deepcopy(template)
                except (TypeError, RuntimeError, MemoryError, NotImplementedError) as exc:
                    reason = f"module_copy_unsupported_{type(exc).__name__}"
            if reason:
                # Reuse this already loaded instance now; later activations use the documented cold path.
                self.cpu_template = None
                self.parking_unavailable = reason
                work = template
            # SAM3SemanticPredictor.setup_model accepts an already constructed module and sets up
            # the target device, precision, normalizers and eval-time caches in the documented order.
            predictor.setup_model(model=work, verbose=False)
            source = "checkpoint" if fresh else "cpu_template"
        self._cuda_bytes()
        self.transitions.append({"event": "sam31_activate", "source": source, "checkpoint_build_seconds": load_s,
                                 "total_seconds": time.perf_counter()-started,
                                 "cpu_template_retained": self.cpu_template is not None,
                                 "fallback_reason": reason})

    def release(self):
        if self.predictor is None:
            return
        started = time.perf_counter()
        before = self._cuda_bytes()
        self.predictor.reset_image()
        self.predictor.reset_prompts()
        self.predictor = None
        self.frame_key = None
        gc.collect()
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
        after = self._cuda_bytes()
        self.transitions.append({"event": "sam31_release", "seconds": time.perf_counter()-started,
                                 "cuda_allocated_before_bytes": before, "cuda_allocated_after_bytes": after,
                                 "cpu_template_retained": self.cpu_template is not None})

    def close(self):
        self.release()
        self.cpu_template = None

    def release_for_reader(self, reader_bytes):
        self.release()
        # mmap/offload can cost less, but retaining a second model is optional. When the full reader
        # checkpoint plus 1 GiB would not fit, give the pending reader that host memory first.
        if (self.cpu_template is not None and reader_bytes and
                self._host_available() < reader_bytes + 1024**3):
            self.cpu_template = None
            self.parking_unavailable = "insufficient_host_headroom_for_reader"
            gc.collect()
            self.transitions.append({"event": "sam31_drop_cpu_template", "fallback_reason": self.parking_unavailable,
                                     "reader_file_bytes": int(reader_bytes)})

    def propose(self, public_rgb, concepts):
        from ultralytics.models.sam import SAM3SemanticPredictor
        if self.predictor is None:
            predictor = SAM3SemanticPredictor(overrides=dict(
                model=str(self.checkpoint), device=self.device, conf=self.threshold,
                task="segment", mode="predict", retina_masks=True, save=False, verbose=False))
            self._activate(predictor)
            self.predictor = predictor
        upright = np.ascontiguousarray(public_rgb[:, ::-1])
        key = (upright.shape, hashlib.sha256(upright).digest())
        if key != self.frame_key:
            # The documented array input is a cv2-style BGR image.
            self.predictor.set_image(np.ascontiguousarray(upright[..., ::-1]))
            self.frame_key = key
        results = []
        for concept in concepts:
            # One query at a time, so label IDs are never misinterpreted across calls.
            pred = self.predictor(text=[concept])[0]
            if pred.masks is None or pred.boxes is None:
                continue
            masks = pred.masks.data.detach().cpu().numpy()
            scores, classes = pred.boxes.conf.tolist(), pred.boxes.cls.tolist()
            # SAM3SemanticPredictor.postprocess upsamples to orig_img.shape[:2] *before* Results.
            if tuple(pred.orig_shape) != upright.shape[:2] or masks.shape != (len(scores), *upright.shape[:2]):
                raise ValueError("SAM3.1 result masks are not on the original image grid")
            if len(classes) != len(scores) or any(c != 0 for c in classes):
                raise ValueError("SAM3.1 returned unexpected class indices for one text concept")
            for mask, score in zip(masks, scores):
                if mask.any():
                    results.append({"label": concept, "mask": np.ascontiguousarray(mask[:, ::-1] > 0.5),
                                    "score": float(score)})
        return results

