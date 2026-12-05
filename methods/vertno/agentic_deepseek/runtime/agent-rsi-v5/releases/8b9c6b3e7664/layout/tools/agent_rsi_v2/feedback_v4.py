"""Expose one task API to the seed and RSI and keep public action evidence paired to its own starts."""
import ast
from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import re

from deepseek_v2 import API, seed_input
import feedback_v3
import feedback_v31
from feedback_v2 import probe_rows, trial_folder
import public_history
import reason_history
from rsi_store_v2 import Ledger

EXTRA = {
    "candidates": " Reading this list does not register any returned ID as the instructed target.",
    "pick": " The ID must already be registered as the matching instructed target. An unregistered or mismatched ID can be refused with zero motion.",
    "observe_container": " Available with an empty hand or a confirmed held object. A held payload must remain observable, the wrist must have a suitable downward attitude and a collision-checked path must exist. A refused view can spend zero macro turns.",
}
EFFECTS = {"contact", "lift", "delivery", "release", "settled", "drawer_motion"}
RECEIPT_MODULES = (
    "skills_v2.py", "skill_interface.py", "placement_v3.py", "contracts.py", "panda_self_depth.py",
    "surface_tracking.py", "inspection_geometry.py", "providers/grasp.py", "providers/grasp_geometry.py",
    "providers/attached_edge.py", "providers/bowl_profile.py", "providers/can_placement.py",
    "providers/local_support.py", "providers/vision.py", "providers/vision_geometry.py",
    "providers/vision_models.py", "providers/vision_checks.py", "providers/vision_server.py",
    "providers/identity.py", "providers/ocr.py",
)
ORIGINAL_NEW_API = dict(feedback_v3.NEW_API)
SKILLS = {key: value + EXTRA.get(key.partition("(")[0], "") for key, value in {**API, **ORIGINAL_NEW_API}.items()}
NEW_API = {key: SKILLS[key] for key in ORIGINAL_NEW_API}
SEED_FIELDS = {"instruction", "standard_steps", "extended_steps", "max_macro_turns"}


def seed(repo, legacy):
    body, images, parent = seed_input(repo, legacy)
    body["skills"] = dict(SKILLS)
    return body, images, parent


@lru_cache(maxsize=1)
def known_reasons():
    import skills_v2
    folder = Path(skills_v2.__file__).parent
    phrases = set()
    for name in RECEIPT_MODULES:
        for node in ast.walk(ast.parse((folder / name).read_bytes())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if " " in s and re.fullmatch(r"[A-Za-z][A-Za-z ,.'()/;-]{2,219}", s):
                    phrases.add(s)
    return frozenset(phrases)


def action_evidence(folder, row):
    commands = json.loads((folder / "commands.json").read_bytes())
    events = [json.loads(line) for line in (folder / "measurements.jsonl").read_bytes().splitlines() if line.strip()]
    official = row["result"]["official"]
    if not isinstance(commands, list) or len(commands) != official["macro_turns"]:
        raise ValueError("Public command count differs from the native macro count")
    return {"macro_commands": len(commands), "completed_skill_receipts": sum(e["kind"] == "skill_receipt" for e in events),
            "physical_event_counts": dict(sorted(Counter(e["kind"] for e in events if e["kind"] in EFFECTS).items())),
            "native_success": official["success_1_5x"], "native_steps_taken": official["steps_taken"]}


def public_actions(study, ledger, state, task, phase):
    if phase != "baseline" and not re.fullmatch(r"r[0-9]{2}p", phase):
        raise ValueError("Action evidence requires the public phase")
    registered = state["plan"]["probe"][task]
    rows = ledger.matched(phase, task, registered)
    if len(set(registered)) != 8 or [r["eid"] for r in rows] != registered or any(r["status"] != "scored" or r["phase"] != phase for r in rows):
        raise ValueError("Action evidence requires eight registered scored public starts in order")
    rows = probe_rows([dict(r, source_role="development_probe") for r in rows], task)
    return [action_evidence(trial_folder(study, r), r) for r in rows]


def summarize_actions(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["physical_event_counts"])
    return {"macro_commands": sum(r["macro_commands"] for r in rows),
            "completed_skill_receipts": sum(r["completed_skill_receipts"] for r in rows),
            "native_successes": sum(r["native_success"] for r in rows), "physical_event_counts": dict(sorted(counts.items())),
            "successful_starts_with_no_completed_receipt": sum(r["native_success"] and not r["completed_skill_receipts"] for r in rows)}


def install():
    # Also keeps the pre-existing compactor's equality check on new public operations intact.
    feedback_v31.feedback_v3.NEW_API = dict(NEW_API)
    reason_history.known_reasons = known_reasons


def compact(path, helper, offered, history):
    path = Path(path)
    match = re.fullmatch(r"round-([0-9]{2})", path.parent.name)
    if not match:
        raise ValueError("Missing registered round")
    n = int(match[1])
    study = path.parents[2]
    packet = json.loads(path.read_bytes())
    header, images, parent = feedback_v31.compact(path, helper, offered, history)
    stored = json.loads((study / "proposals/seed/prompt.json").read_bytes())
    task = header["feedback"]["task"]
    if stored["skills"] != SKILLS or set(stored["tasks"][task]) != SEED_FIELDS:
        raise ValueError("The fresh seed and RSI must share the same public contract")
    header["skills"] = dict(SKILLS)
    header["seed_task"] = stored["tasks"][task]
    with closing(Ledger(study, readonly=True)) as ledger:
        state = ledger.get_state()
        if n != len(state["rounds"]) + 1:
            raise ValueError("Out-of-order public model dispatch")
        ref = state["pool"][task][-1]
        if ref["bundle"] != packet["selected_bundle"]:
            raise ValueError("Public evidence does not identify the current parent")
        actions = public_actions(study, ledger, state, task, ref["p"])
        probes = header["feedback"]["probes"]
        if [p["slot"] for p in probes] != [f"P{i:02d}" for i in range(1, 9)]:
            raise ValueError("Unexpected public roster")
        for probe, actual in zip(probes, actions):
            probe["execution"] = actual
        header["feedback"]["execution_convention"] = ("Count actual macro commands and measured events independently of completed skill receipts. "
            "Native success can end the episode inside a skill, before a return is recorded. Event counts describe observations, not stage awards.")
        previous = reason_history.with_reasons(public_history.describe)(study, ledger, state, task, n)
        if previous and "previous_executed_round" in previous:
            prior = state["rounds"][previous["previous_executed_round"] - 1]
            for role, phase in (("parent", prior["parent"]["p"]), ("candidate", f"r{prior['number']:02d}p")):
                previous[role]["execution"] = summarize_actions(public_actions(study, ledger, state, task, phase))
        public_history.append_summary(header, previous)
    feedback_v31.write_size(header)
    return header, images, parent
