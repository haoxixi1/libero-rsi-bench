"""Public perception interface. One VisionClient instance belongs to one episode at a time.

Run the inference service with python -m providers.vision --help. Inputs and outputs use the
course's own (mirrored) public pixel grid. Masks are uncompressed row-major run lengths
starting with the length of the zero run; decode_mask(result["instances"][i]["mask"]).
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from http.client import HTTPConnection
import json
import time
import uuid

import numpy as np

from .identity import PRODUCTS, appearance, gravity_ccw, inspect_packages
from .vision_geometry import RAMEKIN_TERMS, Tracks, consolidate, decode_mask, encode_mask, frame_arrays, mask_iou, package_surface, view_name, world_points


def queries_list(queries):
    if isinstance(queries, (str, bytes)):
        raise ValueError("queries must be a sequence of separate object phrases")
    queries = list(queries)
    if not 1 <= len(queries) <= 32 or any(not isinstance(q, str) or not q.strip() or len(q) > 120 for q in queries):
        raise ValueError("Expected 1 to 32 nonempty object phrases of up to 120 characters")
    return list(dict.fromkeys(queries))


def intent(query):
    q = " ".join(query.lower().strip(" .").split())
    for product in PRODUCTS:
        if product in q:
            return product, ("can", "carton")
    if "between" in q and "bowl" in q:
        return "between bowls", ("black bowl", "bowl", "plate", *RAMEKIN_TERMS)
    if "ramekin" in q:
        return "ramekin", ("bowl", "plate", *RAMEKIN_TERMS)
    if "drawer" in q and any(word in q for word in ("middle", "central", "center")):
        return "middle drawer", ("drawer handle", "drawer front", "cabinet")
    terms = (("gripper finger", "gripper finger"), ("handle", "drawer handle"), ("drawer front", "drawer front"),
             ("cabinet", "cabinet"), ("black bowl", "black bowl"), ("bowl", "bowl"),
             ("plate", "plate"), ("basket", "basket"), ("carton", "carton"), ("can", "can"),
             ("drawer", "drawer front"))
    for token, label in terms:
        if token in q:
            return label, (label,)
    return q, (q,)


def same_table_object(left, right):
    if left["id"] == right["id"]:
        return True
    a, b = left.get("mask"), right.get("mask")
    if a is not None and b is not None:
        a = decode_mask(a) if isinstance(a, dict) else a
        b = decode_mask(b) if isinstance(b, dict) else b
        return mask_iou(a, b) >= .72
    # Older point-cloud callers can still establish separation without a pixel mask.
    from .grasp_geometry import center
    p, q = center(left), center(right)
    return p is None or q is None or np.linalg.norm(p-q) < .006


def ramekin_reference(items):
    """Use the concept and its visible footprint before asking which black bowl is between the anchors."""
    labels = set(RAMEKIN_TERMS)
    plates = [obj for obj in items if "plate" in obj["categories"]]
    bowls = [obj for obj in items if {"bowl", "black bowl", *labels}.intersection(obj["categories"])]
    independent = [obj for obj in bowls if not any(same_table_object(obj, plate) for plate in plates)]
    independent_ids = {obj["id"] for obj in independent}
    support = [obj for obj in independent if labels.intersection(obj["categories"])]
    evidence = {"semantic_candidates": [obj["id"] for obj in support],
                "shared_plate_footprints": [obj["id"] for obj in bowls if obj["id"] not in independent_ids]}
    exact = [obj for obj in support if "ramekin" in obj["categories"]]
    if len(exact) == 1:
        return exact[0], dict(evidence, method="literal_ramekin")
    if len(support) == 1 and "black bowl" not in support[0]["categories"]:
        return support[0], dict(evidence, method="independent_small_bowl_concept")
    if not support or len(independent) < 2:
        return None, dict(evidence, method="insufficient_independent_references")
    spans = {}
    for obj in independent:
        cloud = np.asarray(obj["points"])
        if len(cloud) < 12:
            return None, dict(evidence, method="incomplete_metric_footprints")
        xy = cloud[:, :2]
        axis = np.linalg.eigh(np.cov(xy, rowvar=False))[1][:, -1]
        q01, q05, q95, q99 = np.quantile(xy @ axis, [.01, .05, .95, .99])
        spans[obj["id"]] = [float(q95-q05), float(q99-q01)]
    ranked = sorted(independent, key=lambda obj: spans[obj["id"]][1])
    smallest = ranked[0]
    has_concept = smallest["id"] in evidence["semantic_candidates"]
    # Compare physical sizes, not image-box sizes. Abstain when partial surfaces have similar spans.
    distinct = 1.10*spans[smallest["id"]][1] < min(spans[obj["id"]][0] for obj in ranked[1:])
    evidence.update(horizontal_spans_m=spans, method="distinct_small_bowl" if has_concept and distinct else "ambiguous_small_bowls")
    return (smallest if has_concept and distinct else None), evidence


def selected(given, identities, items):
    matches = lambda label: [i for i in items if label in i["categories"]]
    if given in PRODUCTS:
        ids = [i["id"] for i in items if identities.get(i["id"], {}).get("product") == given]
        details = {i["id"]: identities[i["id"]] for i in items if i["id"] in identities}
        reason = "unique_readable_package" if len(ids) == 1 else "ambiguous_packages" if ids else "unresolved_packaging"
        return ids, {"reason": reason, "readings": details}
    if given == "ramekin":
        ref, evidence = ramekin_reference(items)
        return ([ref["id"]] if ref else []), dict(evidence, reason="ramekin_reference")
    if given == "between bowls":
        from .grasp_geometry import between
        plates = matches("plate")
        ref, evidence = ramekin_reference(items)
        result = None
        ready = len(plates) == 1 and ref is not None
        if ready:
            targets = [obj for obj in matches("black bowl") if not any(same_table_object(obj, v) for v in (ref, plates[0]))]
            result = between(targets, plates[0], ref)
        reason = "between_on_table" if result else ("ambiguous_or_unmeasured_relation" if ready else "missing_or_ambiguous_anchors")
        return ([result["id"]] if result else []), dict(evidence, reason=reason, plates=[i["id"] for i in plates],
                    ramekins=[ref["id"]] if ref else [])
    if given == "middle drawer":
        candidates = matches("drawer handle")
        positioned = sorted((float(i["center"][2]), i["id"]) for i in candidates if i["center"] is not None)
        cabinets = matches("cabinet")
        if cabinets:
            from .grasp_geometry import drawer_geometry
            fits = [fit for cabinet in cabinets if (fit := drawer_geometry(candidates, cabinet)) is not None]
            if len(fits) == 1:
                fit = fits[0]
                return [fit.handle["id"]], {"reason": "unique_middle_handle_on_cabinet_front",
                                           "reference_handles": list(fit.anchors), "z_and_id": positioned}
            return [], {"reason": "missing_or_ambiguous_cabinet_geometry", "z_and_id": positioned, "fits": len(fits)}
        if len(candidates) == len(positioned) == 3 and min(np.diff([v[0] for v in positioned])) >= 0.018:
            return [positioned[1][1]], {"reason": "three_separated_handles_ranked_by_world_z", "z_and_id": positioned}
        return [], {"reason": "missing_or_ambiguous_handle_levels", "z_and_id": positioned}
    ids = [i["id"] for i in matches(given)]
    return ids, {"reason": "unique_category" if len(ids) == 1 else "multiple_candidates" if ids else "no_visible_candidate",
                 "candidate_ids": ids}


@dataclass
class ViewState:
    tracks: Tracks
    readings: dict = field(default_factory=dict)
    last_step: int = -1
    proposal_key: tuple | None = None
    proposals: list = field(default_factory=list)


class SceneService:
    """State is local to both the client session and camera. Injected backends can run without torch."""
    def __init__(self, backend, reader, ocr, *, max_sessions=8, fingerprint="mock-injected", artifact_lock=None,
                 frame_shape=None):
        self.backend, self.reader, self.ocr = backend, reader, ocr
        self.sessions = OrderedDict()
        self.max_sessions = max_sessions
        self.artifact_lock = artifact_lock
        if artifact_lock is None and fingerprint is not None and not fingerprint.startswith("mock-"):
            raise ValueError("Production fingerprints are computed from selected local artifacts")
        self.fingerprint = artifact_lock.fingerprint if artifact_lock else fingerprint
        self.frame_shape = tuple(frame_shape) if frame_shape is not None else None

    def health(self):
        if self.artifact_lock:
            self.artifact_lock.assert_current()
        return {"status": "ready", "backend": self.backend.name, "reader": type(self.reader).__name__,
                "ocr": type(self.ocr).__name__, "provider_fingerprint": self.fingerprint,
                "input_shape_hw": self.frame_shape,
                "attestation": "content-locked" if self.artifact_lock else "injected" if self.fingerprint
                               else "external-reader-unverified"}

    def reset(self, session):
        self.sessions.pop(session, None)

    def release(self):
        close = getattr(self.reader, "close", self.reader.release)
        close()
        close = getattr(self.backend, "close", self.backend.release)
        close()

    def analyze(self, session, obs, queries, *, view="agentview"):
        started = time.perf_counter()
        view = view_name(view)
        queries = queries_list(queries)
        rgb, depth, k, t, eef = frame_arrays(obs, view)
        if self.artifact_lock:
            self.artifact_lock.assert_current()
        if self.frame_shape is not None and rgb.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {rgb.shape[:2]} disagrees with frozen resolution {self.frame_shape}")
        step = int(obs["step"])
        if step < 0 or not 1 <= min(rgb.shape[:2]) <= max(rgb.shape[:2]) <= 1024:
            raise ValueError("Invalid public step or image extent")
        if session not in self.sessions:
            if len(self.sessions) >= self.max_sessions:
                self.sessions.popitem(last=False)
            self.sessions[session] = {}
        self.sessions.move_to_end(session)
        views = self.sessions[session]
        if view not in views:
            views[view] = ViewState(Tracks(view))
        state = views[view]
        if step < state.last_step:
            raise ValueError("Episode step decreased; reset this client's perception state")
        state.last_step = step
        intents = {q: intent(q) for q in queries}
        concepts = tuple(sorted({label for _, aliases in intents.values() for label in aliases}))
        frame_key = (step, rgb.shape, hashlib.sha256(np.ascontiguousarray(rgb)).digest())
        proposal_key = frame_key + (concepts,)
        if state.proposal_key != proposal_key:
            self.reader.release()
            proposals = self.backend.propose(rgb, concepts)
            for proposal in proposals:
                m = proposal["mask"]
                if m.shape != rgb.shape[:2] or m.dtype != bool or not np.isfinite(proposal["score"]):
                    raise RuntimeError("Segmentation backend returned invalid mask grid or confidence")
            state.proposals, state.proposal_key = proposals, proposal_key
        items = consolidate(state.proposals)
        for item in items:
            surface = item["mask"]
            if view == "agentview" and depth is not None and k is not None and {"can", "carton"}.intersection(item["categories"]):
                surface, item["metric_surface"] = package_surface(surface, depth, k)
            pts = world_points(surface, depth, k, t) if view == "agentview" else np.empty((0, 3))
            item["center"] = np.median(pts, axis=0) if len(pts) >= 6 else None
            item["points"] = pts
        state.tracks.assign(items, frame_key, eef)
        state.readings = {key: val for key, val in state.readings.items() if key in state.tracks.tracks}
        for item in items:
            if not item["continuous"]:
                state.readings.pop(item["id"], None)
        segmentation_s = time.perf_counter() - started
        package_requested = any(name in PRODUCTS for name, _ in intents.values())
        unresolved, appearances = [], {}
        package_mask=None
        angle=gravity_ccw(obs.get("eef_quat")) if view=="wrist" and package_requested else 0.
        if package_requested:
            package_mask=np.zeros(rgb.shape[:2],dtype=bool)
            for item in items:
                if not {"can","carton"}.isdisjoint(item["categories"]):
                    package_mask |= item["mask"]
            for item in items:
                if {"can", "carton"}.isdisjoint(item["categories"]):
                    continue
                key = item["id"]
                exact,thumbnail=appearance(rgb,item)
                x0,y0,x1,y1=item["bbox"]
                radius=int(np.ceil(.85*np.hypot(x1-x0,y1-y0)))+3
                cx,cy=(x0+x1)//2,(y0+y1)//2
                region=np.s_[max(0,cy-radius):cy+radius+1,max(0,cx-radius):cx+radius+1]
                neighbors=package_mask[region] & ~item["mask"][region]
                context=(round(angle,3),hashlib.sha256(neighbors.tobytes()).digest() if neighbors.any() else None)
                current=appearances[key]=(exact,thumbnail,context)
                old = state.readings.get(key)
                recheck = old is None or old[1][2]!=context
                if not recheck and old[1][0] != current[0]:
                    # The moving wrist has no validated world pose. Confirm identities on changed wrist crops.
                    # For fixed-view tracks, reread changed unresolved crops or a visibly different package face.
                    change = np.abs(current[1]-old[1][1]).mean(axis=2)
                    recheck = (view == "wrist" or not old[0]["product"] or change.mean() >= 22
                               or (change > 40).mean() >= .14)
                if recheck:
                    unresolved.append(item)
        model_usage = []
        if unresolved:
            if not self.reader.keep_with_detector:
                if hasattr(self.backend, "release_for_reader"):
                    self.backend.release_for_reader(getattr(self.reader, "host_weight_bytes", None))
                else:
                    self.backend.release()
            decisions = inspect_packages(rgb, unresolved, self.reader, self.ocr, usage=model_usage,
                                         package_mask=package_mask,angle=angle)
            for key, decision in decisions.items():
                decision.update(observed_step=step, observed_view=view)
                state.readings[key] = decision, appearances[key]
        readings = {i["id"]: state.readings[i["id"]][0] for i in items
                    if package_requested and i["id"] in state.readings}
        labels = {}
        for query, (name, _) in intents.items():
            ids, evidence = selected(name, readings, items)
            labels[query] = {"id": ids[0] if len(ids) == 1 else None,
                             "status": "accepted" if len(ids) == 1 else "unknown", "evidence": evidence}
        public = []
        for item in items:
            ident = item["id"]
            out = {key: item[key] for key in ("id", "label", "categories", "bbox", "score", "continuous")}
            out.update(mask=encode_mask(item["mask"]), points=np.round(item["points"], 6).tolist(),
                       center=item["center"].tolist() if item["center"] is not None else None)
            if "metric_surface" in item:
                out["metric_surface"] = item["metric_surface"]
            if ident in readings:
                out["identity"] = readings[ident]
            public.append(out)
        if self.artifact_lock:
            self.artifact_lock.assert_current()
        return {"view": view, "step": step, "shape_hw": list(rgb.shape[:2]), "instances": public, "labels": labels,
                "provider_fingerprint": self.fingerprint, "model_usage": model_usage,
                "geometry": {"world_points": "fixed_public_rgbd" if view == "agentview" and depth is not None
                             and k is not None and t is not None else "unavailable",
                             "bbox": "public_xyxy_half_open", "mask": "row_major_runs_starting_with_zeros"},
                "backend": self.backend.name, "timing": {"segmentation_and_tracking_s": segmentation_s,
                "identity_s": time.perf_counter()-started-segmentation_s, "packages_read": len(unresolved),
                "model_transitions": self.backend.take_transitions() if hasattr(self.backend, "take_transitions") else []}}


def pack_array(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


class VisionClient:
    """Only public RGB, depth, camera matrices and proprioception leave the harness, via loopback."""
    def __init__(self, port=18772, *, timeout=360, session=None):
        self.port, self.timeout = int(port), timeout
        self.session = str(uuid.UUID(session)) if session is not None else str(uuid.uuid4())

    def _request(self, path, data=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request("GET" if data is None else "POST", path, body=None if data is None else
                         json.dumps(data, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            res = conn.getresponse()
            payload = res.read(32*1024**2+1)
            if len(payload) > 32*1024**2:
                raise RuntimeError("Perception response exceeds size limit")
            if res.status != 200:
                raise RuntimeError(f"Perception HTTP {res.status}: "+payload[:500].decode(errors="replace"))
            return json.loads(payload)
        finally:
            conn.close()

    def health(self):
        return self._request("/health")

    def provider_lock(self):
        return self._request("/provider-lock")

    def reset(self):
        return self._request("/reset", {"session": self.session})

    def analyze(self, obs, queries, *, view="agentview"):
        view = view_name(view)
        rgb, depth, k, t, eef = frame_arrays(obs, view)
        return self._request("/analyze", {"session": self.session, "view": view, "step": int(obs["step"]),
               "queries": queries_list(queries), "shape_hw": list(rgb.shape[:2]), "rgb": pack_array(rgb, "u1"),
               "depth_m": None if depth is None else pack_array(depth, "<f4"),
               "K": None if k is None else k.tolist(), "camera_to_world": None if t is None else t.tolist(),
               "eef_pos": None if eef is None else eef.tolist(),
               "eef_quat": None if view!="wrist" or obs.get("eef_quat") is None else np.asarray(obs["eef_quat"]).tolist()})


if __name__ == "__main__":
    from .vision_server import main
    main()
