"""Blind, instance-level comparison of fixed-camera predictions and independent annotations."""
from collections import Counter
import math
import numbers
import re

from gate_a_frames import TASKS, canonical, digest

IOU_MIN = 0.5
ANGLE_MAX_DEG = 25.
AUDIT_REQUIRED = 0.90


def box(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(not isinstance(x, numbers.Real) or not math.isfinite(x) for x in value)):
        raise ValueError("Expected four finite coordinates in public pixel space")
    x, y, u, v = value
    if not (0 <= x < u <= 256 and 0 <= y < v <= 256):
        raise ValueError("Box outside 256 x 256 start frame or zero area")
    return x, y, u, v


def iou(a, b):
    x, y, u, v = box(a)
    X, Y, U, V = box(b)
    overlap = max(0, min(u, U) - max(x, X)) * max(0, min(v, V) - max(y, Y))
    return overlap / ((u-x)*(v-y) + (U-X)*(V-Y) - overlap)


def angle(a, b):
    if a is None:
        return None
    def normalized(v):
        if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(math.isfinite(x) for x in v):
            raise ValueError("Expected a signed world-space drawer direction")
        length = math.sqrt(sum(x*x for x in v))
        if not 0.9 <= length <= 1.1:
            raise ValueError("Drawer direction must be normalized")
        return [x / length for x in v]
    dot = sum(x * y for x, y in zip(normalized(a), normalized(b)))
    return math.degrees(math.acos(max(-1., min(1., dot))))


def validate_gold(task, entry):
    targets = entry["targets"]
    if set(targets) != set(TASKS[task]):
        raise ValueError("Annotation must cover every requested target")
    for target in targets.values():
        if target["visibility"] == "visible":
            box(target["bbox"])
        elif target["visibility"] not in {"absent", "unreadable"} or target.get("bbox") is not None:
            raise ValueError("Set visibility to visible, unreadable or absent and box only visible objects")
    if not isinstance(entry["milk_boxes"], list):
        raise ValueError("Annotate visible milk cartons explicitly, [] for none")
    for milk in entry["milk_boxes"]:
        box(milk)
    if task == "goal_t0":
        geo = entry.get("drawer")
        if not isinstance(geo, dict) or geo.get("visibility") not in {"visible", "unreadable"}:
            raise ValueError("Annotate the three handles and signed outward direction or mark unreadable")
        if geo["visibility"] == "visible":
            handles = geo["handles_low_to_high"]
            if len(handles) != 3 or any(iou(a, b) >= IOU_MIN for i,a in enumerate(handles) for b in handles[i+1:]):
                raise ValueError("Expected three distinct handle boxes in height order")
            middle = targets["middle drawer handle"]
            if middle["visibility"] != "visible" or iou(handles[1], middle["bbox"]) < IOU_MIN:
                raise ValueError("Annotated middle handle disagrees with handle ordering")
            if angle(geo["outward_unit"], geo["outward_unit"]) is None:
                raise ValueError("A visible drawer needs a signed reference normal")


def grade_case(task, prediction, gold):
    validate_gold(task, gold)
    proposals = prediction["instances"]
    objects = {p["id"]: p for p in proposals}
    if len(objects) != len(proposals) or any(not isinstance(k, str) or not k for k in objects):
        raise ValueError("Duplicate or invalid proposal id in the same camera")
    for p in proposals:
        box(p["bbox"])
    labels = prediction["labels"]
    if set(TASKS[task]) != set(labels):
        raise ValueError("Predictions must answer every task-specific query")
    count = Counter()
    selected = []
    for query, annotated in gold["targets"].items():
        decision = labels[query]
        ident = decision.get("id")
        accepted = decision["status"] == "accepted"
        if decision["status"] not in {"unknown", "accepted"} or (accepted and ident not in objects) or (not accepted and ident is not None):
            raise ValueError("Unresolved or inconsistent predicted instance")
        visible = annotated["visibility"] == "visible"
        count["required_decisions"] += 1
        count["visible"] += int(visible)
        count["accepted"] += int(accepted)
        count["abstained"] += int(not accepted)
        if visible:
            count["recalled"] += int(any(iou(p["bbox"], annotated["bbox"]) >= IOU_MIN for p in proposals))
        if not accepted:
            continue
        predicted = objects[ident]["bbox"]
        milk_match = any(iou(predicted, m) >= IOU_MIN for m in gold["milk_boxes"])
        duplicate = any(ident == oid or iou(predicted, prev) >= IOU_MIN for oid,prev in selected)
        selected.append((ident, predicted))
        count["milk_accepted"] += int(milk_match)
        count["duplicate_targets"] += int(duplicate)
        count["correct"] += int(visible and iou(predicted, annotated["bbox"]) >= IOU_MIN and not milk_match and not duplicate)
        count["accepted_unreadable_or_absent"] += int(not visible)
    if task == "goal_t0":
        count["drawer_cases"] += 1
        reference = gold["drawer"]
        guessed = prediction.get("drawer") or {}
        ids = guessed.get("handles_low_to_high", [])
        if reference["visibility"] == "visible" and len(set(ids)) == len(ids) == 3 and all(i in objects for i in ids):
            matched = all(iou(objects[i]["bbox"], b) >= IOU_MIN for i,b in zip(ids, reference["handles_low_to_high"]))
            count["three_handles"] += int(matched)
            selected_middle = labels["middle drawer handle"]["id"]
            delta = angle(guessed.get("outward_unit"), reference["outward_unit"])
            count["drawer_plan"] += int(matched and selected_middle == ids[1] and delta is not None and delta <= ANGLE_MAX_DEG)
    return count


def metrics(count):
    frac = lambda a, b: count[a] / count[b] if count[b] else None
    return {**dict(count), "candidate_recall": frac("recalled", "visible"),
            "effective_accuracy": frac("correct", "required_decisions"), "accuracy_when_accepted": frac("correct", "accepted"),
            "coverage": frac("accepted", "required_decisions"), "abstention_rate": frac("abstained", "required_decisions"),
            "three_handle_rate": frac("three_handles", "drawer_cases"), "drawer_plan_rate": frac("drawer_plan", "drawer_cases")}


def score(index, predictions, gold):
    split = predictions["split"]
    checksum = digest(canonical(index))
    if (predictions["schema"] != "air5023-start-predictions-v2" or predictions.get("complete") is not True
            or gold.get("schema") != "air5023-independent-labels-v2"
            or gold.get("frame_index_sha256") != checksum or predictions.get("frame_index_sha256") != checksum
            or gold["split"] != split or split not in {"audit", "tune"} or gold.get("blind_source") != "human_public_frames"):
        raise ValueError("Index, split, prediction provenance and independent public labels must match")
    cohort = {r["id"]: r["task"] for r in index["cases"] if r["split"] == split}
    expected = 40 if split == "audit" else 60
    if len(cohort) != expected or set(cohort) != set(predictions["cases"]) or set(cohort) != set(gold["cases"]):
        raise ValueError("A complete predeclared split and a result for every case are required")
    grouped = {task: Counter() for task in TASKS}
    for ident, task in cohort.items():
        grouped[task].update(grade_case(task, predictions["cases"][ident]["agentview"], gold["cases"][ident]))
    per_task = {k: metrics(v) for k,v in grouped.items()}
    totals = metrics(sum(grouped.values(), Counter()))
    fingerprint = predictions["provider_fingerprint"]
    eligible = (isinstance(fingerprint, str) and re.fullmatch(r"sha256:[a-f0-9]{64}", fingerprint) is not None
                and predictions.get("backend") in {"mm-grounding-dino+sam2.1", "sam3.1-still-ultralytics"})
    passed = (split == "audit" and eligible and all(v["effective_accuracy"] >= AUDIT_REQUIRED for v in per_task.values())
              and totals.get("milk_accepted", 0) == 0 and totals.get("duplicate_targets", 0) == 0
              and (totals["drawer_plan_rate"] or 0.) >= AUDIT_REQUIRED)
    return {"schema": "air5023-gate-a-v2", "passed": passed, "provider_fingerprint": fingerprint,
            "frame_index_sha256": checksum, "labels_sha256": digest(canonical(gold)), "split": split,
            "thresholds": {"box_iou_min": IOU_MIN, "required_per_task": AUDIT_REQUIRED,
                           "drawer_outward_angle_max_deg": ANGLE_MAX_DEG},
            "metrics": {"overall": totals, "by_task": per_task}, "runtime": predictions.get("runtime", {})}
