"""Summarize measured parent and candidate actions on the eight registered public starts."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re

from deepseek_v2 import API
from feedback_v2 import probe_rows, trial_folder
from feedback_v3 import NEW_API
from process_eval import TARGETS
from rsi_store_v2 import Ledger


OPS = {name.partition("(")[0] for name in (*API, *NEW_API)}
LEVELS = ("S1", "S2", "S3", "S4", "S5")
CONVENTION = ("Eight registered public practice starts per policy. Stage columns S1 through S5 count starts "
              "reaching each ordered stage for that target. First unverified is the stage after its measured prefix. "
              "For each operation, attempted_starts and ok_starts count distinct starts; calls_by_status counts actual calls.")


def public_inputs(study, rows, registered, task):
    rows = list(rows)
    if len(rows) != 8 or len(set(registered)) != 8 or [r["eid"] for r in rows] != registered:
        raise ValueError("Only the eight registered public starts in their original order may enter the history")
    verified = probe_rows([dict(r, source_role="development_probe") for r in rows], task)
    result = []
    for row in verified:
        raw = trial_folder(study, row) / "measurements.jsonl"
        prefix = row["result"]["process"]["prefix_by_target"]
        if set(prefix) != set(TARGETS[task]) or any(type(v) is not int or not 0 <= v <= 5 for v in prefix.values()):
            raise ValueError("Unexpected public stage coverage")
        calls = []
        for line in raw.read_bytes().splitlines():
            event = json.loads(line)
            if event["kind"] == "skill_receipt":
                operation, status = event["operation"], event["status"]
                if operation not in OPS or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", status):
                    raise ValueError("Unexpected public operation or status")
                calls.append([operation, status])
        result.append({"prefix": {target: prefix[target] for target in TARGETS[task]}, "calls": calls})
    return result


def aggregate(records, task):
    if len(records) != 8:
        raise ValueError("Eight public measurements are required")
    stages, first = {}, {}
    for target in TARGETS[task]:
        depths = [row["prefix"][target] for row in records]
        stages[target] = [sum(depth >= i for depth in depths) for i in range(1, 6)]
        first[target] = dict(sorted(Counter(LEVELS[depth] if depth < 5 else "complete" for depth in depths).items()))
    operations = {}
    for row in records:
        by_op = {}
        for name, status in row["calls"]:
            by_op.setdefault(name, Counter())[status] += 1
        for name, counts in by_op.items():
            out = operations.setdefault(name, {"attempted_starts": 0, "ok_starts": 0, "calls_by_status": Counter()})
            out["attempted_starts"] += 1
            out["ok_starts"] += int(counts["ok"] > 0)
            out["calls_by_status"].update(counts)
    return {"stage_counts": stages, "first_unverified_stage_counts": first, "operations": operations}


def describe(study, ledger, state, task, before):
    same = [r for r in state["rounds"] if r["number"] < before and r["task"] == task]
    measured = next((r for r in reversed(same) if r["kind"] == "evaluated"), None)
    if not same:
        return None
    meta = {"public_starts": 8, "measurement_convention": CONVENTION}
    if same[-1]["kind"] == "rejected":
        meta["most_recent_unexecuted_round"] = same[-1]["number"]
    if measured is None:
        return meta
    n = measured["number"]
    meta["previous_executed_round"] = n
    registered = state["plan"]["probe"][task]
    for role, phase in (("parent", measured["parent"]["p"]), ("candidate", f"r{n:02d}p")):
        if phase != "baseline" and not re.fullmatch(r"r[0-9]{2}p", phase):
            raise ValueError("Private or unregistered phase refused")
        rows = ledger.matched(phase, task, registered)
        meta[role] = aggregate(public_inputs(study, rows, registered, task), task)
    return meta


def append_summary(header, public):
    if public is not None:
        if "previous_public_execution" in header:
            raise ValueError("Duplicate public action-effect history")
        header["previous_public_execution"] = public
    return header


def add_to_compactor(original):
    def compact(path, helper, offered, history):
        header, images, parent = original(path, helper, offered, history)
        path = Path(path)
        match = re.fullmatch(r"round-([0-9]{2})", path.parent.name)
        if not match:
            raise ValueError("Missing registered feedback round")
        n = int(match[1])
        if n < 5:
            raise ValueError("Prospective history begins in round 5")
        study = path.parents[2]
        with closing(Ledger(study, readonly=True)) as ledger:
            state = ledger.get_state()
            if n != len(state["rounds"]) + 1:
                raise ValueError("History requested for an out-of-order model dispatch")
            public = describe(study, ledger, state, header["feedback"]["task"], n)
        return append_summary(header, public), images, parent
    return compact
