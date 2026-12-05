"""Restore seed API semantics and measured placement diagnostics in the RSI feedback packet."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evolution_v3 import canonical
import feedback_v2
import observation_text_v4 as feedback_v3
from rsi_store_v2 import Ledger


COUNT_KEYS = ("grid", "edge", "support", "obstacle", "occupied", "feasible")
RESTORED = {"pick", "place", "open_drawer"}
UNCHANGED = {"observe_container", "carry_segment", "container_report"}
BOX_COLUMNS = ("box_number", "id", "bbox_xyxy", "annotated_bbox_xyxy")


def measured_fields(source):
    value = source.get("seen_floor")
    if value is not None and type(value) is not bool:
        raise ValueError("Expected a measured boolean or unknown for seen_floor")
    output = {"seen_floor": value}
    counts = source.get("counts")
    if isinstance(counts, dict):
        known = {key: counts[key] for key in COUNT_KEYS if key in counts}
        if any(type(number) is not int or number < 0 for number in known.values()):
            raise ValueError("Invalid public placement rejection count")
        output["counts"] = known
    return output


def enrich_calls(calls, originals):
    if len(calls) != len(originals):
        raise ValueError("Public receipt count differs from its recorded episode")
    for call, source in zip(calls, originals):
        if any(call.get(k) != source.get(k) for k in ("operation", "start_step", "end_step")):
            raise ValueError("Mismatched public skill occurrence")
        traces = [row for row in source.get("placement_trace", [])[-4:] if isinstance(row, dict)]
        exported = call.get("placement_trace", [])
        if len(traces) != len(exported):
            raise ValueError("Mismatched placement traces")
        for before, after in zip(traces, exported):
            if any(before.get(k) != after.get(k) for k in ("phase", "step")):
                raise ValueError("Mismatched placement branch")
            after.update(measured_fields(before))
        returned = source.get("result")
        if source.get("operation") == "container_report" and isinstance(returned, dict):
            if "counts" in returned or "seen_floor" in returned:
                info = measured_fields(returned)
                call.setdefault("placement_trace", []).append(dict(info, phase="container_report", step=source["end_step"]))


def export_feedback(study, out, **kwargs):
    from feedback_v2 import probe_rows, trial_folder

    study, out = Path(study).resolve(), Path(out)
    rows = list(kwargs["rows"])
    task = kwargs["task"]
    selected = probe_rows(rows, task)
    ledger = Ledger(study, readonly=True)
    try:
        registered = ledger.get_state()["plan"]["probe"][task]
    finally:
        ledger.close()
    if len(rows) != 8 or [row["eid"] for row in selected] != registered:
        raise ValueError("Feedback requires the exact eight registered public starts, in order")
    raw = {}
    for index, row in enumerate(selected):
        path = trial_folder(study, row) / "measurements.jsonl"
        events = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        raw[f"P{index + 1:02d}"] = [event for event in events if event.get("kind") == "skill_receipt"]
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".feedback31-") as temporary:
        staged = Path(temporary) / "packet"
        packet = feedback_v2.export_feedback(study, staged, **dict(kwargs, rows=rows))
        for row in packet["per_probe"] + packet["examples"]:
            enrich_calls(row["operation_trace"]["calls"], raw[row["slot"]])
        (staged / "feedback.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(out)
    return packet


def write_size(header):
    header.pop("character_counts", None)
    source_fields = ("parent_source", "bound_helper_source", "offered_sources")
    counts = {"non_source": len(canonical({k: v for k, v in header.items() if k not in source_fields})),
              "policy_sources": len(header["parent_source"]) + len(header["bound_helper_source"]) + sum(map(len, header["offered_sources"].values()))}
    header["character_counts"] = counts
    return len(canonical(header))


def remove_empty_call_details(feedback):
    calls = [probe["last_call"] for probe in feedback["probes"] if probe.get("last_call")]
    for case in feedback["cases"]:
        calls.extend(case["measured_calls"])
    for call in calls:
        for key in ("last_motion", "last_checks"):
            if not call.get(key):
                call.pop(key, None)


def pack_image_boxes(feedback):
    boxes = [frame for asset in feedback["attachments"] for frame in asset["frames"] if frame.get("boxes")]
    if not boxes:
        return
    feedback["box_columns"] = list(BOX_COLUMNS)
    for frame in boxes:
        if any(set(box) - set(BOX_COLUMNS) for box in frame["boxes"]):
            raise ValueError("Unexpected public image-box field")
        frame["boxes"] = [[box.get(key) for key in BOX_COLUMNS] for box in frame["boxes"]]


def compact(packet_path, helper, offered, history):
    packet_path = Path(packet_path)
    header, images, parent = feedback_v3.compact(packet_path, helper, offered, history)
    seed = json.loads((packet_path.parents[2] / "proposals/seed/prompt.json").read_bytes())["skills"]
    if header["skills"].keys() != seed.keys():
        raise ValueError("RSI and shared seed public API lists differ")
    for key, text in seed.items():
        operation = key.partition("(")[0]
        if operation in RESTORED:
            header["skills"][key] = text
        if operation in UNCHANGED and header["skills"][key] != text:
            raise ValueError("A shared public API description changed")

    # The original length limiter may shorten the last call in the eight-probe roster.
    packet = json.loads(packet_path.read_bytes())
    for probe, exported in zip(header["feedback"]["probes"], packet["per_probe"]):
        if probe["slot"] != exported["slot"]:
            raise ValueError("Public roster changed during summarization")
        calls = exported["operation_trace"]["calls"]
        if calls and calls[-1].get("placement_trace") and probe.get("last_call"):
            probe["last_call"]["branch_evidence"] = calls[-1]["placement_trace"]
    if write_size(header) > 22000:
        remove_empty_call_details(header["feedback"])
        pack_image_boxes(header["feedback"])
        write_size(header)
    return header, images, parent
