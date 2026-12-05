"""Read a completed V3 phase. Only preregistered public probes expose individual evidence."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys


def distribution(counts):
    return [{"value": key, "count": count} for key, count in counts.most_common()]


def aggregate_results(rows):
    from physical_milestones import summarize_physical

    result = summarize_physical(rows)
    for task, task_summary in result["tasks"].items():
        population = [row["result"]["process"]["prefix_by_target"] for row in rows if row["task"] == task]
        task_summary["ordered_stage_coverage"] = {
            target: {"S" + str(stage): sum(observations.get(target, 0) >= stage for observations in population)
                     for stage in range(1, 6)}
            for target in task_summary["by_object"]
        }
    hardware = [row["result"].get("gpu", {}) for row in rows]
    peak = [gpu["peak_used_mib"] for gpu in hardware if gpu.get("peak_used_mib") is not None]
    starts = [datetime.fromisoformat(row["started"]) for row in rows]
    ends = [datetime.fromisoformat(row["ended"]) for row in rows]
    result["operational"] = {
        "elapsed_seconds": (max(ends) - min(starts)).total_seconds(),
        "episode_seconds": round(sum(row["result"]["wall_sec"] for row in rows), 2),
        "peak_gpu_mib": max(peak, default=None),
        "gpu_measured_episodes": len(peak),
        "steps": sum(row["result"]["official"]["steps_taken"] for row in rows),
        "macro_actions": sum(row["result"]["official"]["macro_turns"] for row in rows),
        "policy_errors": sum(bool(row["result"].get("policy_error")) for row in rows),
        "provider_errors": sum(bool(row["result"]["process"].get("provider_errors")) for row in rows),
        "process_issues": sum(bool(row["result"]["process"].get("issues")) for row in rows),
    }
    return result


def paired_dev(before, after):
    old = {row["eid"]: row for row in before}
    new = {row["eid"]: row for row in after}
    if len(old) != 100 or old.keys() != new.keys():
        raise ValueError("Expected the same 100 complete development starts")
    comparison = {}
    for task in sorted({row["task"] for row in before}):
        group = [eid for eid, row in old.items() if row["task"] == task]
        stats = {}
        for metric in ("success_1_0x", "success_1_5x"):
            pairs = [(old[e]["result"]["official"][metric], new[e]["result"]["official"][metric]) for e in group]
            stats[metric] = {"gained": pairs.count((False, True)), "lost": pairs.count((True, False)),
                             "both": pairs.count((True, True)), "neither": pairs.count((False, False))}
        comparison[task] = stats
    return comparison


def same_policy_repeats(study, before, after):
    from feedback_v2 import trial_folder

    old = {row["eid"]: row for row in before}
    result = {}
    for row in after:
        previous = old.get(row["eid"])
        if not previous or row["module"] != previous["module"]:
            continue
        counts = result.setdefault(row["task"], {"same_policy_pairs": 0, "measured_command_pairs": 0,
                                                 "identical_commands": 0, "different_official": 0,
                                                 "different_stage_prefix": 0})
        counts["same_policy_pairs"] += 1
        a, b = previous["result"], row["result"]
        counts["different_official"] += any(a["official"][key] != b["official"][key]
                                            for key in ("success_1_0x", "success_1_5x"))
        counts["different_stage_prefix"] += a["process"]["prefix_by_target"] != b["process"]["prefix_by_target"]
        paths = [trial_folder(study, entry) / "commands.json" for entry in (previous, row)]
        if all(path.is_file() for path in paths):
            counts["measured_command_pairs"] += 1
            counts["identical_commands"] += paths[0].read_bytes() == paths[1].read_bytes()
    return result


def probe_diagnostics(study, state, ledger):
    from feedback_v2 import inspect_probe, operation_trace

    evidence = {}
    for task, ids in state["plan"]["probe"].items():
        rows = ledger.matched("baseline", task, ids)
        if len(rows) != 8 or {row["eid"] for row in rows} != set(ids):
            raise ValueError("Public practice roster mismatch")
        blockers, operations, last_calls = Counter(), Counter(), Counter()
        slots = []
        for index, row in enumerate(rows):
            public = inspect_probe(study, task, dict(row, source_role="development_probe"), index)
            summary = public["summary"]
            calls = operation_trace(public["events"])["calls"]
            blocker = summary["blocking_failure"] or {}
            reason = (blocker.get("reason") or blocker.get("kind") or "no_recorded_blocker")
            label = "official_success" if summary["success"] else str(reason)
            blockers[label] += 1
            operations.update(str(call["operation"]) for call in calls)
            last = calls[-1] if calls else {}
            last_calls[str(last.get("operation", "no_recorded_skill"))] += 1
            slots.append({"slot": summary["slot"], "official": summary["success"], "blocking": label,
                          "last_call": {k: last[k] for k in ("operation", "status", "reason", "macros_used") if k in last},
                          "prefix": row["result"]["process"]["prefix_by_target"]})
        evidence[task] = {"public_starts": len(rows), "blocking": distribution(blockers), "slots": slots,
                          "all_skill_calls": distribution(operations), "last_skill": distribution(last_calls)}
    return evidence


def provider_use(study):
    usage = []
    for file in sorted((study / "proposals").glob("*/completion.json")):
        answer = json.loads(file.read_bytes())
        sent = json.loads(file.with_name("dispatched.json").read_bytes())
        usage.append({"proposal": file.parent.name, "catalog_name": answer["advertised_family"]["catalog_name"],
                      "returned_model": answer["returned_model"], "usage": answer["usage"],
                      "elapsed_seconds": (datetime.fromisoformat(answer["completed"]) - datetime.fromisoformat(sent["time"])).total_seconds()})
    return usage


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Report already exists with different bytes")
    else:
        temporary = path.with_suffix(".partial")
        temporary.write_bytes(data)
        temporary.replace(path)


def main():
    ap = argparse.ArgumentParser()
    for name in ("workspace", "release", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("phase", choices=("baseline", "final"))
    args = ap.parse_args()
    sys.path.insert(0, str(args.release / "layout/tools/agent_rsi_v2"))
    from rsi_store_v2 import Ledger

    study = args.workspace / "runs/formal-v3"
    journal = Ledger(study, readonly=True)
    try:
        state = journal.get_state()
        rows = journal.trials(args.phase)
        if len(rows) != 100 or any(row["status"] != "scored" for row in rows):
            raise ValueError("Phase has not finished")
        report = {"phase": args.phase, "bundle": state["baseline" if args.phase == "baseline" else "champion"],
                  "development_only": True, "performance": aggregate_results(rows), "provider": provider_use(study)}
        if args.phase == "baseline":
            report["public_probe_diagnostics"] = probe_diagnostics(study, state, journal)
            smoke_rows = journal.trials("smoke")
            report["smoke"] = aggregate_results(smoke_rows)
            report["same_policy_smoke_repeats"] = same_policy_repeats(study, smoke_rows, rows)
        else:
            agent = journal.trials("baseline")
            report["paired_with_agent"] = paired_dev(agent, rows)
            report["same_policy_final_repeats"] = same_policy_repeats(study, agent, rows)
        data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        write_once(args.output, data)
        print(json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "phase": args.phase}))
    finally:
        journal.close()


if __name__ == "__main__":
    main()
