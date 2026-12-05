"""Count completed skill receipts from the two previously evaluated public policies."""
import ast
from collections import Counter
from functools import lru_cache
from importlib.util import find_spec
import json
from pathlib import Path
import re

from feedback_v2 import probe_rows, trial_folder
from public_history import OPS


SCOPE = ("Counts are completed public skill receipts grouped by operation, status and original reason. "
         "An episode can finish before the last call returns. no_reason_reported means the receipt had no reason. "
         "dynamic_detail_omitted means an event-specific reason could not be reduced to a fixed public explanation.")


@lru_cache(maxsize=1)
def known_reasons():
    # Only repeat fixed prose from the two frozen public skill implementations.
    words = set()
    for module in ("skills_v2", "skill_interface"):
        path = Path(find_spec(module).origin)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if " " in value and re.fullmatch(r"[A-Za-z][A-Za-z ,.'()/;-]{2,219}", value):
                    words.add(value)
    return frozenset(words)


def public_reason(reason):
    if reason is None or reason == "":
        return "no_reason_reported"
    if not isinstance(reason, str):
        return "dynamic_detail_omitted"
    known = known_reasons()
    if reason in known:
        return reason
    # Drop trailing payloads such as IDs, coordinates or arrays. Never forward arbitrary event text.
    for match in reversed(tuple(re.finditer(r":|;| \(| \[", reason[:240]))):
        prefix = reason[:match.start()].rstrip()
        if prefix in known:
            return prefix
    return "dynamic_detail_omitted"


def reason_counts(study, ledger, registered, task, phase):
    if phase != "baseline" and not re.fullmatch(r"r[0-9]{2}p", phase):
        raise ValueError("Reason history requires the public phase")
    rows = ledger.matched(phase, task, registered)
    if (len(set(registered)) != 8 or [r["eid"] for r in rows] != registered
            or any(r["phase"] != phase or r["status"] != "scored" for r in rows)):
        raise ValueError("Expected the eight scored public starts in registered order")
    counts = {}
    for row in probe_rows([dict(r, source_role="development_probe") for r in rows], task):
        for line in (trial_folder(study, row) / "measurements.jsonl").read_bytes().splitlines():
            event = json.loads(line)
            if event["kind"] != "skill_receipt":
                continue
            op, status = event["operation"], event["status"]
            if op not in OPS or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", status):
                raise ValueError("Unknown public operation or status")
            counts.setdefault(op, {}).setdefault(status, Counter())[public_reason(event.get("reason"))] += 1
    return counts


def with_reasons(original):
    def describe(study, ledger, state, task, before):
        report = original(study, ledger, state, task, before)
        if report is None or "previous_executed_round" not in report:
            return report
        n = report["previous_executed_round"]
        record = next(r for r in state["rounds"] if r["number"] == n and r["task"] == task)
        registered = state["plan"]["probe"][task]
        for role, phase in (("parent", record["parent"]["p"]), ("candidate", f"r{n:02d}p")):
            counts = reason_counts(study, ledger, registered, task, phase)
            totals = {op: {status: sum(group.values()) for status, group in by_status.items()}
                      for op, by_status in counts.items()}
            expected = {op: v["calls_by_status"] for op, v in report[role]["operations"].items()}
            if totals != expected:
                raise ValueError("Reason counts differ from the underlying public status counts")
            report[role]["reason_counts_by_operation_and_status"] = counts
        report["reason_count_scope"] = SCOPE
        return report
    return describe
