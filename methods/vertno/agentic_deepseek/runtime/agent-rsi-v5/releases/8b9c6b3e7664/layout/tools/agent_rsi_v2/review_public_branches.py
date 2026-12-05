"""Collect measured skill calls from the eight public starts for one completed RSI round."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formal_summary import aggregate_results, write_once


def describe(study, ledger, task, public_ids, phase):
    from feedback_v2 import inspect_probe, operation_trace
    from feedback_v3 import short_call

    rows = ledger.matched(phase, task, public_ids)
    if len(rows) != 8 or {row["eid"] for row in rows} != set(public_ids):
        raise ValueError("Expected the eight registered public starts")
    slots = []
    for index, row in enumerate(rows):
        public = inspect_probe(study, task, dict(row, source_role="development_probe"), index)
        trace = operation_trace(public["events"])
        slots.append({"slot": public["summary"]["slot"], "official": public["summary"]["success"],
                      "stage": row["result"]["process"]["prefix_by_target"],
                      "calls": [short_call(item) for item in trace["calls"]],
                      "blocking": public["summary"]["blocking_failure"]})
    return slots


def official_pairs(before, after):
    old = {row["eid"]: row["result"]["official"] for row in before}
    new = {row["eid"]: row["result"]["official"] for row in after}
    if old.keys() != new.keys() or len(old) != len(before) or len(new) != len(after):
        raise ValueError("Unmatched trial sets")
    out = {}
    for metric in ("success_1_0x", "success_1_5x"):
        pairs = [(old[k][metric], new[k][metric]) for k in old]
        out[metric] = {"before": sum(a for a, _ in pairs), "after": sum(b for _, b in pairs),
                       "gained": pairs.count((False, True)), "lost": pairs.count((True, False))}
    return out


def round_metrics(state, record, ledger):
    task = record["task"]
    out = {"task": task, "kind": record["kind"], "reserved": record["resets"], "comparisons": {}}
    if record["kind"] != "evaluated":
        return out
    for split, key in (("probe", "p"), ("validation", "v")):
        ids = state["plan"][split][task]
        candidate = ledger.matched(f"r{record['number']:02d}{key}", task, ids)
        if len(candidate) != len(ids):
            raise ValueError("Incomplete candidate phase")
        group = {"n": len(ids), "candidate": aggregate_results(candidate)["operational"]}
        for name in ("parent", "champion_before"):
            before = ledger.matched(record[name][key], task, ids)
            group[name] = official_pairs(before, candidate)
        out["comparisons"][split] = group
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("release", type=Path)
    ap.add_argument("number", type=int, choices=range(1, 11))
    args = ap.parse_args()
    sys.path.insert(0, str(args.release / "layout/tools/agent_rsi_v2"))
    from rsi_store_v2 import Ledger

    study = args.workspace / "runs/formal-v3"
    journal = Ledger(study, readonly=True)
    try:
        state = journal.get_state()
        record = state["rounds"][args.number - 1]
        label = "round-" + str(args.number).zfill(2)
        audit = study / "reviews" / label / "audit.json"
        digest = hashlib.sha256(audit.read_bytes()).hexdigest()
        if record["number"] != args.number or digest != record["audit_sha256"]:
            raise ValueError("Round record does not match archive")
        task = record["task"]
        phases = {"parent": record["parent"]["p"], "champion_before": record["champion_before"]["p"]}
        if record["kind"] == "evaluated":
            phases["candidate"] = f"r{args.number:02d}p"
        ids = state["plan"]["probe"][task]
        packet = {"round": args.number, "task": task, "audit": digest, "role_to_phase": phases,
                  "public_only": True, "phases": {p: describe(study, journal, task, ids, p) for p in sorted(set(phases.values()))}}
        data = (json.dumps(packet, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
        output = args.workspace / "reports/formal-v3" / label / "public-branches.json"
        write_once(output, data)
        metrics = round_metrics(state, record, journal)
        write_once(output.with_name("round-metrics.json"), (json.dumps(metrics, indent=1) + "\n").encode())
        print(json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "file_bytes": len(data), "audit": digest}))
    finally:
        journal.close()


if __name__ == "__main__":
    main()
