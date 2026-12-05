"""Run the two preregistered five-round blocks on a fresh shared seed and a pinned substrate."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SUBSTRATE = "53b4238ce251e0fa865bfe2c8fb69365ec41c01f926da9823da13f27bda4acb4"
THREAD = "mcp:1f2c7119-d83d-4419-90aa-6a7872175bed"
CHECKPOINTS = (5, 10)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def qualified(branch):
    manifest = HERE / "manifest.json"
    cert = read(branch / "evidence/dual-regression.json")
    if cert["substrate"] != SUBSTRATE or cert["code"] != digest(manifest) or set(cert["environments"]) != {"wsl", "gpu"}:
        raise ValueError("Missing dual V4 qualification")
    for name, expected in read(manifest).items():
        if "/" in name or digest(HERE / name) != expected:
            raise ValueError("Changed V4 source: " + name)
    for name, data in cert["environments"].items():
        if not data["passed"] or data["skipped"] or data["base"] != 185 or data["v4"] < 8 or data["replay_tasks"] != 4 or digest(branch / "evidence" / (name + "-regression.log")) != data["log_sha"]:
            raise ValueError("Incomplete " + name + " regression")
    if not (branch / "evidence/cache-switch.json").is_file():
        raise ValueError("The isolated shared cache has not been verified")
    return cert


def machine_file(study, n):
    return study / "reviews" / f"round-{n:02d}" / "machine.json"


def install_gate(native):
    def check(study, state, n):
        rec = state["rounds"][n - 1]
        folder = machine_file(study, n).parent
        data = read(folder / "machine.json")
        if (rec["number"] != n or data["round"] != n or data["audit_sha256"] != rec["audit_sha256"]
                or digest(folder / "audit.json") != rec["audit_sha256"] or data["campaign"] != state["campaign_nonce"]
                or data["decision"] != "continue" or data["automation"] != "preregistered machine review"
                or data["request_sha"] != rec["request_sha"]):
            raise ValueError("Round integrity gate stopped at " + str(n))
        if n in CHECKPOINTS:
            return native(study, state, n)
        return "continue"
    return check


def review(ledger, state, number):
    import campaign_v3 as campaign
    from review_public_branches import round_metrics
    from paired_diagnosis import stages
    row = state["rounds"][number - 1]
    study = ledger.dir
    task = row["task"]
    folder = study / "proposals" / f"round-{number:02d}"
    cloud = read(folder / "completion.json")
    packet = read(folder / "request.json")
    seed = read(study / "proposals/seed/prompt.json")
    prompt = read(folder / "prompt.json")
    audit = machine_file(study, number).parent / "audit.json"
    if (row["number"] != number or row["request_sha"] != cloud["wire_sha256"] or cloud["wire_sha256"] != packet["wire_sha256"]
            or digest(audit) != row["audit_sha256"] or prompt["skills"] != seed["skills"]
            or prompt["seed_task"] != seed["tasks"][task] or len(prompt["feedback"]["probes"]) != 8):
        raise ValueError("Candidate, evidence and cloud records differ")
    metrics = round_metrics(state, row, ledger)
    physical = {}
    errors = []
    if row["kind"] == "evaluated":
        for split, letter in (("probe", "p"), ("validation", "v")):
            ids = state["plan"][split][task]
            old = ledger.matched(row["parent"][letter], task, ids)
            new = ledger.matched(f"r{number:02d}{letter}", task, ids)
            physical[split] = {"parent": stages(old), "candidate": stages(new)}
            ops = metrics["comparisons"][split]["candidate"]
            if ops["provider_errors"] or ops["process_issues"] or ops["gpu_measured_episodes"] != len(ids):
                errors.append(split + " had a provider, process or measurement integrity issue")
    note = {"automation": "preregistered machine review", "campaign": state["campaign_nonce"], "round": number, "task": task,
            "kind": row["kind"], "audit_sha256": row["audit_sha256"], "request_sha": row["request_sha"],
            "hypothesis": row.get("hypothesis"), "rejection": row.get("reason"), "metrics": metrics, "physical": physical,
            "promotion": row.get("against_champion"), "proposal_resets": row["resets"], "total_resets": ledger.count(),
            "provider_id": cloud["id"], "usage": cloud["usage"], "decision": "halt" if errors else "continue",
            "integrity_errors": errors}
    campaign.save(machine_file(study, number), note)
    if errors:
        raise RuntimeError("Machine review found an integrity issue; see the immutable round report")
    return note


def main(action, original, key):
    branch = original / "v4"
    study = branch / "runs/formal-v3"
    release = original / "releases" / SUBSTRATE[:12]
    common = original.parent / "agent-rsi"
    sys.path[:0] = [str(HERE), str(release / "layout/tools/agent_rsi_v2"), str(common / "sources/LIBERO-plus"),
                    str(common / "sources/libero-rsi-bench")]
    import campaign_v3 as campaign
    import feedback_v4
    import proposal_v4
    import round_gate_v3
    from formal_summary import paired_dev, aggregate_results, same_policy_repeats
    from rsi_store_v2 import Ledger, immutable
    args = SimpleNamespace(workspace=original, release=release, legacy=common / "tools/agent_rsi", repo=common / "sources/libero-rsi-bench",
                           key=key, gemini_thread=THREAD, mock_frames=False, retry_incomplete=False)
    cert = qualified(branch)
    if campaign.validate_release(args) != SUBSTRATE:
        raise ValueError("Frozen substrate mismatch")
    legacy = campaign.load_legacy(args.legacy)
    tasks, dev = legacy.read_protocol(args.repo)
    episodes = {ep["episode_id"]: ep for ep in dev}
    feedback_v4.install()
    campaign.seed_input, campaign.NEW_API = feedback_v4.seed, dict(feedback_v4.NEW_API)
    round_gate_v3.verify_review = install_gate(round_gate_v3.verify_review)
    study.mkdir(parents=True, exist_ok=True)
    with legacy.writer(study), closing(Ledger(study)) as ledger:
        state = ledger.get_state()
        if not state:
            if action != "first" or ledger.count():
                raise ValueError("A clean first block must start from a new empty ledger")
            immutable(study / "locks/reviewer-public.pem", (original / "option-a/reviewer-public.pem").read_bytes())
            campaign.generate_seed(args, ledger, args.legacy, tasks, dev)
            state = ledger.get_state()
        marker = read(study / "v3-study.json")
        plan = campaign.preregister(dev)
        if (marker["code"] != SUBSTRATE or marker["source_lock"] != campaign.source_lock(args.repo) or state["plan"] != plan
                or marker["nonce"] != state["campaign_nonce"] or state["gemini_thread"] != THREAD):
            raise ValueError("Fresh study or task assignments changed")
        protocol = {"code": cert["code"], "substrate": SUBSTRATE, "campaign": marker["nonce"], "baseline": state["baseline"],
                    "checkpoints": list(CHECKPOINTS), "reset_limit": 448, "public_per_task": 8, "validation_per_task": 16,
                    "native_gemini_thread": THREAD, "course_comparison": "independent learning replication on dev"}
        campaign.save(study / "v4-study.json", protocol)
        if action in ("first", "second"):
            lower, upper = (0, 5) if action == "first" else (5, 10)
            if state["frozen"] or not lower <= len(state["rounds"]) < upper:
                raise ValueError("Batch outside its authorised range")
            if lower and round_gate_v3.verify_review(study, state, lower) != "continue":
                raise ValueError("Midpoint review stopped this study")
            report = campaign.baseline(args, ledger, state, episodes, tasks)
            if not proposal_v4.eligible(report["totals"]):
                raise ValueError("Zero physical steps and native successes in 100 baseline starts")
            while len(state["rounds"]) < upper:
                for done in state["rounds"]:
                    if not machine_file(study, done["number"]).is_file():
                        review(ledger, state, done["number"])
                round_gate_v3.next_allowed(study, state)
                if not state["active"]:
                    proposal_v4.propose(args, ledger, state)
                if state["active"]:
                    campaign.evaluate(args, ledger, state, episodes, tasks)
                n = len(state["rounds"])
                note = review(ledger, state, n)
                print(json.dumps({"round": n, "task": note["task"], "kind": note["kind"], "total_resets": ledger.count(),
                                  "audit": note["audit_sha256"], "checkpoint": n in CHECKPOINTS}), flush=True)
            return {"stopped_at_checkpoint": upper, "resets": ledger.count()}
        if action != "final" or len(state["rounds"]) != 10 or state["active"]:
            raise ValueError("Final evaluation requires ten complete rounds")
        if any(round_gate_v3.verify_review(study, state, i) != "continue" for i in range(1, 11)):
            raise ValueError("Reviewer has not authorised final evaluation")
        state["frozen"] = True
        ledger.save_state(state)
        rows = campaign.run_batch(ledger, state, "final", plan["final"], state["champion"], episodes, tasks, args)
        old = ledger.trials("baseline")
        if len(rows) != 100 or any(r["status"] != "scored" for r in rows):
            raise ValueError("Incomplete final comparison")
        campaign.save(study / "final-physical.json", campaign.summarize_physical(rows))
        paired = {"per_task": paired_dev(old, rows), "same_policy_repeats": same_policy_repeats(study, old, rows),
                  "agent": aggregate_results(old), "rsi": aggregate_results(rows), "total_resets": ledger.count()}
        campaign.save(study / "final-pairs.json", paired)
        return {"physical": paired["rsi"]["totals"], "resets": ledger.count()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("first", "second", "final"))
    parser.add_argument("original", type=Path)
    parser.add_argument("key", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.action, args.original.resolve(), args.key)))
