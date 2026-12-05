"""Read aggregate paired outcomes and detailed public execution effects after a completed round."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys


def stages(rows):
    targets = sorted({name for row in rows for name in row["result"]["process"]["prefix_by_target"]})
    return {
        "n": len(rows),
        "targets": {name: [sum(row["result"]["process"]["prefix_by_target"].get(name, 0) >= level for row in rows)
                           for level in range(1, 6)] for name in targets},
        "official": [sum(row["result"]["official"][key] for row in rows) for key in ("success_1_0x", "success_1_5x")],
        "physical_ge1": sum(sum(max(0, v - 2) for v in row["result"]["process"]["prefix_by_target"].values()) >= 1 for row in rows),
        "physical_ge2": sum(sum(max(0, v - 2) for v in row["result"]["process"]["prefix_by_target"].values()) >= 2 for row in rows),
    }


def public_execution(study, rows):
    from feedback_v2 import trial_folder
    operations, reasons, slots = Counter(), Counter(), []
    for i, row in enumerate(rows):
        folder = trial_folder(study, row)
        raw = [json.loads(line) for line in (folder / "measurements.jsonl").read_bytes().splitlines() if line.strip()]
        selected = []
        for event in raw:
            if event.get("kind") != "skill_receipt":
                continue
            op = event["operation"]
            operations[op] += 1
            reason = event.get("reason")
            if reason:
                reasons[(op, reason)] += 1
            if op in ("pick", "place", "look_closer", "locate", "open_drawer", "observe_container", "carry_segment", "container_report"):
                retained = {k: event[k] for k in ("operation", "status", "reason", "start_step", "end_step", "arguments",
                                                    "macros_used", "macros_remaining") if k in event}
                for k in ("result", "placement_trace"):
                    if k in event:
                        retained[k] = event[k]
                selected.append(retained)
        effects = [{k: event[k] for k in ("kind", "step", "query", "status", "reason", "object_before_xyz", "object_after_xyz",
                   "opening_m", "travel_m", "safe_to_open", "relative_motion_m", "gap_m", "bottom_gap_interval_m",
                   "max_relative_motion_m", "wrist_before_open", "support_points", "seen_floor") if k in event}
                   for event in raw if event.get("kind") in ("contact", "lift", "delivery", "settled", "release", "drawer_motion")]
        slots.append({"slot": f"P{i + 1:02d}", "stage": row["result"]["process"]["prefix_by_target"],
                      "official": row["result"]["official"]["success_1_0x"], "calls": selected, "effects": effects})
    return {"operation_counts": dict(operations), "call_reasons": [[op, reason, n] for (op, reason), n in reasons.most_common()],
            "slots": slots}


def main(branch, release, number):
    sys.path[:0] = [str(release / "layout/tools/agent_rsi_v2"), str(branch / "operations")]
    from rsi_store_v2 import Ledger
    from formal_summary import write_once
    study = branch / "runs/formal-v3"
    with closing(Ledger(study, readonly=True)) as ledger:
        state = ledger.get_state()
        record = state["rounds"][number - 1]
        task = record["task"]
        result = {"number": number, "family_round": 1 + number, "task": task, "kind": record["kind"],
                  "family_resets_after_round": 132 + sum(r["resets"] for r in state["rounds"][:number]),
                  "aggregate": {}, "public_execution": {}}
        for split, key in (("probe", "p"), ("validation", "v")):
            ids = state["plan"][split][task]
            phases = {"parent": record["parent"][key], "champion": record["champion_before"][key]}
            if record["kind"] == "evaluated":
                phases["candidate"] = f"r{number:02d}{key}"
            result["aggregate"][split] = {}
            for role, phase in phases.items():
                rows = ledger.matched(phase, task, ids)
                if len(rows) != len(ids):
                    raise ValueError("Missing preregistered comparison")
                result["aggregate"][split][role] = stages(rows)
                if split == "probe" and phase not in result["public_execution"]:
                    result["public_execution"][phase] = public_execution(study, rows)
        result["tested_decision"] = {k: record[k] for k in ("against_parent", "against_champion") if k in record}
        output = branch / "reports/formal-v3" / f"round-{number:02d}" / "paired-diagnosis.json"
        write_once(output, (json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode())
        print(json.dumps({"aggregate": result["aggregate"], "kind": record["kind"]}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
