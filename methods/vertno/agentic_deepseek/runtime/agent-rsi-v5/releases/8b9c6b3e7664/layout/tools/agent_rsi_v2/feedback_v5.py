"""V5 public dispatch adapter. Install once in the V5 process, before creating its seed."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image

from deepseek_v2 import API, verify_asset
from evidence_v2 import Recorder
import feedback_v4
import feedback_v31
from feedback_v2 import CAMERAS, ORIENTATION, local_file, trial_folder
from feedback_evidence import describe, failed_receipt, survey_counts
from rsi_store_v2 import Ledger, immutable


def public_phase(phase):
    return phase == "baseline" or isinstance(phase, str) and re.fullmatch(r"r[0-9]{2}p", phase) is not None


def registered_recorder(folder):
    if not folder or not folder.name.isdecimal() or folder.parent.name != "trials":
        return False
    study = folder.parent.parent
    if not (study / "campaign.sqlite").is_file():
        return False
    with closing(Ledger(study, readonly=True)) as ledger:
        row = ledger.db.execute("SELECT phase,task,eid FROM trials WHERE id=?", (int(folder.name),)).fetchone()
        if row is None or not public_phase(row["phase"]):
            return False
        return row["eid"] in ledger.get_state()["plan"]["probe"][row["task"]]


class PublicFailureRecorder(Recorder):
    """Keep exactly the observation of the first failed manipulation/identity/survey call."""
    def __init__(self, folder=None):
        super().__init__(folder)
        self.capture_failure = registered_recorder(self.folder)
        self.first_failed_step = None
        self.first_failed_obs = None

    def save_event(self, event):
        super().save_event(event)
        with self.lock:
            if self.capture_failure and self.first_failed_step is None and failed_receipt(event):
                self.first_failed_step = event["end_step"]
                self.first_failed_obs = next((obs for obs in reversed(self.pair)
                                              if obs.get("step") == self.first_failed_step), None)

    def finish(self, official_success=None):
        frames = super().finish(official_success)
        with self.lock:
            if (self.first_failed_obs is not None and official_success is not True
                    and not any(f.get("step") == self.first_failed_step for f in frames.values())):
                self._persist([self.first_failed_obs], ("first_failed_tool",))
            self.first_failed_obs = None
        return frames


def public_records(study, ledger, state, task, phase):
    if not public_phase(phase):
        raise ValueError("Diagnostic traces require a public probe phase")
    registered = state["plan"]["probe"][task]
    rows = ledger.matched(phase, task, registered)
    if len(set(registered)) != 8 or [r["eid"] for r in rows] != registered or any(
            r["phase"] != phase or r["task"] != task or r["status"] != "scored" for r in rows):
        raise ValueError("Expected exactly eight registered scored public trials")
    output = []
    for i, row in enumerate(rows):
        folder = trial_folder(study, row)
        events = [json.loads(line) for line in local_file(folder, "measurements.jsonl").read_bytes().splitlines() if line]
        diagnostics = describe(events,task)
        first = diagnostics["first_failed_tool"]
        frame = None
        if first and row["result"]["official"]["success_1_5x"] is False:
            for tag, saved in row["result"].get("frames", {}).items():
                if saved.get("step") == first["step"] and all(cam in saved.get("views", {}) for cam in CAMERAS):
                    frame = (tag, saved)
                    break
        output.append((f"P{i+1:02d}", diagnostics, folder, frame))
    return output


def failure_pair(study, packet_dir, record, role):
    slot, facts, folder, (tag, saved) = record
    if tag not in ("before", "after", "prior_clue", "reading", "last_reading", "first_failed_tool"):
        raise ValueError("Unexpected capture label")
    assets, images = [], []
    for cam in CAMERAS:
        path = local_file(folder, f"{tag}/{cam}.png")
        if saved["views"][cam] != path.relative_to(study).as_posix():
            raise ValueError("Failure image is not from this trial, step and camera")
        raw = path.read_bytes()
        source_sha = sha256(raw).hexdigest()
        if source_sha != saved["artifact_sha256"][cam + ".png"]:
            raise ValueError("Failure PNG differs from the trial-time digest")
        with Image.open(BytesIO(raw)) as im:
            if im.format != "PNG" or im.mode != "RGB":
                raise ValueError("Expected the original RGB PNG")
            upright = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            buffer = BytesIO()
            upright.save(buffer, format="PNG")
            data = buffer.getvalue()
            filename = f"failure-{role}-{slot}-{cam}-{saved['step']}.png"
            asset = {"file": filename, "step": saved["step"], "camera": cam, "layout": "single_clean",
                     "width": im.width, "height": im.height, "sensor_width": im.width, "orientation": ORIENTATION,
                     "source_sha256": source_sha, "source_rgb_sha256": sha256(im.tobytes()).hexdigest(),
                     "clean_rgb_sha256": sha256(upright.tobytes()).hexdigest(), "sha256": sha256(data).hexdigest()}
        verify_asset(data, asset)
        immutable(packet_dir / filename, data)
        assets.append(asset)
        images.append((filename, data))
    return assets, images


def install(skills):
    """Connect the seed, RSI, recorder and historical operation validation to one V5 contract."""
    import campaign_v3
    import proposal_v4
    import public_history
    import reason_history
    import rsi_engine_v2
    if not set(feedback_v4.ORIGINAL_NEW_API).union(API).issubset(skills):
        raise ValueError("The V5 contract must include every inherited skill signature")
    feedback_v4.SKILLS = dict(skills)
    feedback_v4.NEW_API = {k: v for k, v in skills.items() if k not in API}
    feedback_v4.install()
    public_history.OPS.update(k.partition("(")[0] for k in skills)
    reason_history.OPS = public_history.OPS
    campaign_v3.seed_input, campaign_v3.NEW_API = seed, dict(feedback_v4.NEW_API)
    proposal_v4.compact, proposal_v4.export_feedback = compact, export_feedback
    rsi_engine_v2.Recorder = PublicFailureRecorder


seed = feedback_v4.seed
export_feedback = feedback_v31.export_feedback


def compact(path, helper, offered, history):
    path = Path(path).resolve()
    header, images, parent = feedback_v4.compact(path, helper, offered, history)
    study, feedback = path.parents[2], header["feedback"]
    task = feedback["task"]
    with closing(Ledger(study, readonly=True)) as ledger:
        state = ledger.get_state()
        phase = state["pool"][task][-1]["p"]
        current = public_records(study, ledger, state, task, phase)
        sources = [("parent", current)]
        previous = header.get("previous_public_execution", {}).get("previous_executed_round")
        if previous and phase != f"r{previous:02d}p":
            sources.append(("previous_candidate", public_records(study, ledger, state, task, f"r{previous:02d}p")))
    info = {"scope":"only registered public practice starts, anonymized per policy",
            "interpretation":"A missing reading is unknown. Candidate counts describe processed detections at the survey end step. "
            "A zero candidate list does not identify which detector, threshold, or fallback failed. Rejection counts are "
            "positions ruled OUT. Feasible single-payload positions need not admit two objects simultaneously. "
            "A failed call can consume no motion. Positive rise is up; null means the corresponding measurement was not made.",
            "parent": {slot: facts for slot, facts, _, _ in current}, "survey_counts":{},
            "pictured_first_failures":[]}
    new_assets, added = [], []
    for role, records in sources:
        info["survey_counts"][role] = survey_counts([r[1] for r in records])
        available = [r for r in records if r[3] is not None]
        if not available:
            continue
        # Document the source of a representative real failure; prefer two-camera survey failures when available.
        record = min(available, key=lambda r:(r[1]["first_failed_tool"]["operation"] != "observe_container", r[0]))
        assets, pair = failure_pair(study, path.parent, record, role)
        new_assets.extend(assets)
        added.extend(pair)
        info["pictured_first_failures"].append({"policy":role, "slot":record[0], **record[1]["first_failed_tool"],
                                                "pictures":[a["file"] for a in assets]})
    info["first_failure_image_coverage"] = {role:[r[0] for r in records if r[3] is not None]
                                            for role,records in sources}
    # Wire stays within eight images. Remove whole prior before/after camera pairs when substituting an exact failure.
    keep = {name for name, _ in images[:8-len(added)]}
    feedback["attachments"] = [a for a in feedback["attachments"] if a["file"] in keep] + new_assets
    for case in feedback["cases"]:
        case["pictures"] = [name for name in case["pictures"] if name in keep]
    images = [(name, data) for name, data in images if name in keep] + added
    feedback["failure_diagnostics"] = info
    feedback_v31.write_size(header)
    return header, images, parent
