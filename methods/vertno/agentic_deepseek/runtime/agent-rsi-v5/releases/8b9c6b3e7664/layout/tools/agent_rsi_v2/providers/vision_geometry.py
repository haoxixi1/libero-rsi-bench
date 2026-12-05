"""Geometry on the public LIBERO observation grid. Boxes are half-open xyxy."""
from __future__ import annotations

import numpy as np


RAMEKIN_TERMS = ("ramekin", "small ceramic bowl", "small dipping bowl")


def view_name(value):
    if value in ("wrist", "robot0_eye_in_hand"):
        return "wrist"
    if value == "agentview":
        return value
    raise ValueError(f"Unknown public view {value!r}")


def frame_arrays(obs, view):
    view = view_name(view)
    key = "robot0_eye_in_hand" if view == "wrist" else view
    def get(mapping):
        return mapping.get(view, mapping.get(key))
    rgb = np.asarray(get(obs["images"]))
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected H x W x 3 public RGB uint8")
    depth = get(obs.get("depth", {}))
    if depth is not None:
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.shape != rgb.shape[:2] or depth.dtype.kind != "f":
            raise ValueError("Expected aligned H x W metric floating depth")
    k = get(obs.get("camera_intrinsics", {}))
    t = get(obs.get("camera_extrinsics", {}))
    if k is not None:
        k = np.asarray(k, dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("Invalid camera intrinsic matrix")
    if t is not None:
        t = np.asarray(t, dtype=float)
        # The public grid is horizontally mirrored; its camera basis can have determinant -1.
        if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
            raise ValueError("Invalid public camera-to-world matrix")
    eef = obs.get("eef_pos")
    if eef is not None:
        eef = np.asarray(eef, dtype=float)
        if eef.shape != (3,) or not np.isfinite(eef).all():
            raise ValueError("Invalid public eef_pos")
    return rgb, depth, k, t, eef


def encode_mask(mask):
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected nonempty 2D mask")
    flat = mask.ravel()
    transitions = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.r_[0, transitions, flat.size]).tolist()
    if flat[0]:
        lengths.insert(0, 0)
    return {"shape": list(mask.shape), "counts": lengths}


def decode_mask(encoded):
    h, w = encoded["shape"]
    if any(type(n) is not int or n <= 0 or n > 4096 for n in (h, w)):
        raise ValueError("Invalid mask dimensions")
    runs = encoded["counts"]
    if not isinstance(runs, list) or not runs or len(runs) > h * w + 1:
        raise ValueError("Invalid mask run count")
    if any(type(v) is not int or v < 0 for v in runs) or sum(runs) != h * w:
        raise ValueError("Mask runs do not cover its pixel grid")
    return np.repeat(np.arange(len(runs)) % 2, runs).reshape(h, w).astype(bool)


def pixel_box(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Empty instance mask")
    return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]


def upright_box(public_box, width):
    x0, y0, x1, y1 = public_box
    return [width - x1, y0, width - x0, y1]


def world_points(mask, depth, k, t, limit=2048):
    """Backproject aligned visible RGB-D pixels, in metres, on the original (mirrored) grid."""
    if depth is None or k is None or t is None:
        return np.empty((0, 3))
    yy, xx = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if not len(xx):
        return np.empty((0, 3))
    zz = depth[yy, xx].astype(float)
    if len(xx) > limit:
        select = np.linspace(0, len(xx)-1, limit, dtype=int)
        xx, yy, zz = xx[select], yy[select], zz[select]
    rays = np.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], np.ones(len(xx))), axis=1)
    return (rays * zz[:, None]) @ t[:3, :3].T + t[:3, 3]


def package_surface(mask, depth, k):
    """Separate visible depth surfaces within one SAM package mask, retaining a unique main surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    selected = np.zeros_like(mask, dtype=bool)
    valid = mask & np.isfinite(depth) & (depth > .02) & (depth < 3.)
    yy, xx = np.nonzero(valid)
    if not len(yy):
        return selected, {"valid_pixels": 0, "main_pixels": 0, "next_pixels": 0}
    box = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
    valid, z = valid[box], depth[box]
    ids = np.full(valid.shape, -1, dtype=int)
    ids[valid] = np.arange(len(yy))
    ends = []
    focal = min(k[0, 0], k[1, 1])
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        # Two neighbouring rays through the side of a curved package can have different depths.
        # Bound the allowable step by their pixel footprint and never bridge a distant surface.
        tolerance = np.clip(.004 + 2.5 * np.minimum(z[a], z[b]) / focal, .006, .022)
        linked = valid[a] & valid[b] & (np.abs(z[a] - z[b]) <= tolerance)
        ends.append((ids[a][linked], ids[b][linked]))
    starts, stops = (np.concatenate(v) for v in zip(*ends))
    graph = coo_matrix((np.ones(len(starts), dtype=bool), (starts, stops)), shape=(len(yy), len(yy)))
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    leader = int(np.argmax(counts))
    n = int(counts[leader])
    second = int(max(np.delete(counts, leader), default=0))
    if n >= .70 * len(labels) and n >= 3 * second:
        keep = labels == leader
        selected[yy[keep], xx[keep]] = True
    return selected, {"valid_pixels": len(yy), "main_pixels": n, "next_pixels": second}


def mask_iou(a, b):
    if a.shape != b.shape:
        return 0.0
    overlap = np.count_nonzero(a & b)
    return overlap / max(1, int(np.count_nonzero(a)) + int(np.count_nonzero(b)) - overlap)


def family(cats):
    groups = {"bowl": {"bowl", "black bowl", *RAMEKIN_TERMS}, "package": {"can", "carton"},
              "cabinet": {"cabinet", "drawer front"}, "gripper finger": {"gripper finger"}}
    return {next((g for g, members in groups.items() if c in members), c) for c in cats}


def consolidate(detections):
    """Unify duplicate proposals without merging multiple drawer handles into their common front."""
    kept = []
    for d in sorted(detections, key=lambda x: -x["score"]):
        mask = d["mask"]
        if not mask.any():
            continue
        compatible = [v for v in kept if family(v["categories"]) & family([d["label"]])]
        same = next((v for v in compatible if mask_iou(v["mask"], mask) >= 0.72), None)
        if same is not None:
            if d["label"] not in same["categories"]:
                same["categories"].append(d["label"])
        else:
            kept.append(dict(label=d["label"], categories=[d["label"]], mask=mask, bbox=pixel_box(mask),
                             score=float(d["score"])))
    for item in kept:
        if "black bowl" in item["categories"] and "bowl" not in item["categories"]:
            item["categories"].append("bowl")
    return kept


class Tracks:
    """Episode- and camera-local association. A missing mask is never emitted as current evidence."""
    def __init__(self, view):
        self.view = view
        self.tracks = {}
        self.next_id = 1
        self.time = 0
        self.last_frame = None

    def _similarity(self, old, item, eef):
        if not (family(old["categories"]) & family(item["categories"])):
            return 0.0
        iou = mask_iou(old["mask"], item["mask"])
        a, b = old["center"], item["center"]
        if a is None or b is None:
            return iou if iou >= 0.24 else 0.0
        distance = np.linalg.norm(a-b)
        # A previously near-hand object may now follow the public end-effector displacement.
        if old["eef"] is not None and eef is not None and np.linalg.norm(old["eef"]-a) < 0.105:
            predicted = a + eef-old["eef"]
            distance = min(distance, np.linalg.norm(predicted-b))
        if distance >= 0.105:
            return 0.0
        return 0.68 * (1 - distance/0.105) + 0.32 * iou

    def assign(self, items, frame_key, eef):
        if frame_key != self.last_frame:
            self.time += 1
            self.last_frame = frame_key
        self.tracks = {key: t for key, t in self.tracks.items() if self.time-t["time"] <= 3}
        ids = list(self.tracks)
        scores = np.zeros((len(items), len(ids)))
        for i, item in enumerate(items):
            for j, key in enumerate(ids):
                scores[i, j] = self._similarity(self.tracks[key], item, eef)
        for i, item in enumerate(items):
            key = None
            if ids:
                j = int(scores[i].argmax())
                best = scores[i, j]
                row = np.delete(scores[i], j)
                col = np.delete(scores[:, j], i)
                if best >= 0.24 and best - max(row.max(initial=0), col.max(initial=0)) >= 0.10:
                    key = ids[j]
            if key is None:
                prefix = "w" if self.view == "wrist" else "a"
                key = prefix + str(self.next_id)
                self.next_id += 1
            previous = self.tracks.get(key)
            continuous = previous is not None and self.time - previous["time"] <= 1
            item["id"] = key
            item["continuous"] = continuous
            self.tracks[key] = dict(mask=item["mask"], center=item["center"], categories=item["categories"],
                                    time=self.time, eef=eef)

