"""Offline development runner for the four AIR5023 tasks at benchmark b452ab36."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from policy_review import review_source


TASKS = ("spatial_t0", "object_t0", "goal_t0", "long_t0")
# Selected before looking at any outcomes. Each task has 25 locked dev starts.
SELECTION_STARTS = (0, 6, 12, 18)
DEV_SHA = "561cf8de8b3a15fc3bd287f69c60b7e43872e790e3fcb667c00d3c02165d0161"
MANIFEST_SHA = "e50864bdb1b2bc796933a323de1ed6562a3a9c35503c300bbb06f144fe2bca02"
CODE_MODEL = "deepseek-flash"
SELECT_BUDGET = 96  # v0 plus five candidates, sixteen trials each
DIAGNOSE_BUDGET = 84


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_protocol(root):
    manifest_text = (root / "protocol/tasks_manifest.json").read_text(encoding="utf-8")
    if sha(manifest_text.encode()) != MANIFEST_SHA:
        raise ValueError("tasks_manifest.json differs from benchmark b452ab36")
    # The pinned lock is pretty-printed. Stop at the end of dev before sealed rows.
    with (root / "protocol/splits.lock.json").open(encoding="utf-8") as stream:
        for line in stream:
            if line.rstrip() == '    "dev": [':
                break
        lines = []
        for line in stream:
            if line.rstrip() == "    ],":
                break
            lines.append(line)
    dev = json.loads("[" + "".join(lines) + "]")
    if sha(canonical(dev)) != DEV_SHA:
        raise ValueError("Dev split differs from benchmark b452ab36")
    return json.loads(manifest_text)["tasks"], dev


def plan_for(dev):
    return {
        name: [ep["episode_id"] for ep in dev if (ep["init_state_id"] in SELECTION_STARTS) == selecting]
        for name, selecting in [("selection", True), ("diagnosis", False)]
    }


def write_state(study, state):
    dest = study / "study.json"
    temp = dest.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, dest)


@contextmanager
def writer(study):
    """One process per study; the OS releases the lock if a worker dies."""
    study.mkdir(parents=True, exist_ok=True)
    with (study / ".writer.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another writer holds this study") from exc
        yield


def environment(repo, args):
    if args.backend == "libero" and args.runtime_lock is None:
        raise ValueError("Pass --runtime-lock with the actual installed setup and weight identities")
    lock = json.loads(args.runtime_lock.read_text(encoding="utf-8")) if args.runtime_lock else {}
    if args.backend == "libero":
        for key in ("vision", "simulator", "assets", "dependencies", "determinism"):
            if not lock.get(key):
                raise ValueError("Missing runtime-lock field: " + key)
    return {
        "backend": args.backend, "perception": "rgbd_projection", "control": "macro_target_eef",
        "cloud_code_model": CODE_MODEL, "runtime_lock": lock, "driver_sha256": sha(Path(__file__).read_bytes()),
        "reviewer_sha256": sha(Path(__file__).with_name("policy_review.py").read_bytes()),
        "harness_sha256": {p.name: sha(p.read_text(encoding="utf-8").encode())
                           for p in sorted((repo / "harness").glob("*.py"))},
        "dev_sha256": DEV_SHA, "manifest_sha256": MANIFEST_SHA, "keyframes": args.keyframes,
    }


def snapshot(study, state, source, class_name, number, parent_sha):
    data = source.read_bytes()
    digest = sha(data)
    issues = review_source(data, str(source))
    directory = study / ("rejected_sources" if issues else "policies")
    directory.mkdir(exist_ok=True)
    dest = directory / (digest + (".txt" if issues else ".py"))
    if not dest.exists():
        pending = dest.with_suffix(".tmp")
        with pending.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, dest)
    if sha(dest.read_bytes()) != digest:
        raise ValueError("Policy snapshot was changed")
    audit = {"round": number, "class": class_name, "source_sha256": digest, "parent_sha256": parent_sha,
             "reviewer_sha256": state["environment"]["reviewer_sha256"],
             "status": "rejected" if issues else "passed", "diagnostics": issues}
    reviews = state.setdefault("policy_reviews", [])
    if not any(all(previous.get(k) == value for k, value in audit.items()) for previous in reviews):
        reviews.append(dict(audit, time=now()))
        write_state(study, state)
    if issues:
        raise ValueError("Policy AST review rejected source; see study.json: " + json.dumps(issues, ensure_ascii=False))
    return {"sha256": digest, "class": class_name}


def load_snapshot(study, version):
    path = study / "policies" / (version["sha256"] + ".py")
    data = path.read_bytes()
    if sha(data) != version["sha256"]:
        raise ValueError("Policy snapshot was changed")
    issues = review_source(data, str(path))
    if issues:
        raise ValueError("Archived policy failed pre-import review: " + json.dumps(issues, ensure_ascii=False))
    module_name = "rsi_policy_" + version["sha256"]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Execute exactly the inspected bytes, independent of filesystem or bytecode cache changes.
    exec(compile(data, str(path), "exec", dont_inherit=True), module.__dict__)
    from harness.policy_protocol import ImperativePolicyBase
    cls = getattr(module, version["class"])
    if not issubclass(cls, ImperativePolicyBase) or cls.family != "agentic" or cls.control_mode != "macro_target_eef":
        raise ValueError("Use ImperativePolicyBase, family=agentic and control_mode=macro_target_eef")
    if cls.act is not ImperativePolicyBase.act:
        raise ValueError("Implement run_episode; leave the benchmark's macro accounting intact")
    return PublicPolicy(cls())


class PublicPolicy:
    """Keep the same visual observation contract for mock and real backends."""
    family = "agentic"
    control_mode = "macro_target_eef"
    keys = ("images", "depth", "camera_intrinsics", "camera_extrinsics", "instruction", "step",
            "remaining_steps", "eef_pos", "eef_quat", "gripper_opening", "gripper_qpos",
            "state", "joint_pos", "joint_vel")

    def __init__(self, policy):
        self.policy = policy

    def reset(self, meta):
        self.policy.reset({k: meta[k] for k in ("instruction", "standard_steps", "extended_steps",
                                                "max_macro_turns", "control_mode")})

    def act(self, obs):
        public = {k: obs[k] for k in self.keys if k in obs}
        action, cost = self.policy.act(public)
        from evidence import motion
        motion(public, action, cost)
        return action, cost

    @property
    def last_episode_error(self):
        return self.policy.last_episode_error

    def close(self):
        self.policy.close()


def scored(batch):
    return {trial["episode_id"]: trial["result"] for trial in batch["trials"] if trial["status"] == "scored"}


def decide(parent, candidate):
    old, new = scored(parent), scored(candidate)
    if len(old) != 16 or old.keys() != new.keys():
        raise ValueError("Selection requires 16 identical, scored dev episodes")
    gains = {t: 0 for t in TASKS}
    wins, losses = [], []
    for eid, result in new.items():
        delta = int(result["success_1_0x"]) - int(old[eid]["success_1_0x"])
        gains[result["task_key"]] += delta
        if delta > 0:
            wins.append(eid)
        elif delta < 0:
            losses.append(eid)
    return {"promoted": sum(gains.values()) >= 1 and min(gains.values()) >= 0,
            "delta_standard_success_by_task": gains, "gained": wins, "lost": losses}


def run_batch(study, state, batch, ids, episodes, tasks, retry):
    import evidence
    from harness.budget_tracker import CostLedger
    from harness.env_adapter import create_env_adapter, rollout_episode
    diagnosis = batch["phase"] == "diagnosis"
    cap = DIAGNOSE_BUDGET if diagnosis else SELECT_BUDGET
    attempts = sum(len(b["trials"]) for b in state["batches"] if (b["phase"] == "diagnosis") == diagnosis)
    done = scored(batch)
    seen = {t["episode_id"] for t in batch["trials"]}
    missing = [eid for eid in ids if eid not in done and (eid not in seen or (retry and not diagnosis))]
    if len(missing) + attempts > cap:
        raise ValueError("Insufficient remaining dev budget for this batch, including failed attempts")
    if not missing:
        return
    policy = load_snapshot(study, batch["version"])
    config = state["environment"]
    try:
        env = create_env_adapter(config["backend"], perception_mode=config["perception"], control_mode=config["control"])
        if config["backend"] == "libero" and config["keyframes"]:
            env = evidence.RecordedEnvironment(env)
        try:
            for eid in missing:
                if config["backend"] == "libero":
                    evidence.check_space(study)
                ep = episodes[eid]
                trial = {"episode_id": eid, "task_key": ep["task_key"], "seed": ep["seed"],
                         "init_state_id": ep["init_state_id"], "started": now(), "status": "started"}
                batch["trials"].append(trial)
                write_state(study, state)  # Reserve before reset; a crash remains chargeable.
                ledger = CostLedger()
                start = time.monotonic()
                try:
                    frames = None
                    if config["keyframes"]:
                        frames = study / "frames" / str(batch["phase"]) / str(len(batch["trials"]))
                    full_media = frames is not None and config["backend"] == "libero"
                    if full_media:
                        frames.mkdir(parents=True, exist_ok=True)
                    evidence.begin(frames / "decisions" if full_media else None)
                    result = rollout_episode(env, policy, ep, tasks[ep["task_key"]], ledger=ledger, keyframes_dir=frames,
                                             video_path=frames / "episode.mp4" if full_media else None)
                    trial["result"] = result.to_dict()
                    if full_media and not (frames / "episode.mp4").is_file():
                        raise RuntimeError("Video encoder did not produce the requested dual-camera recording")
                    trial["policy_error"] = getattr(policy, "last_episode_error", None)
                    trial["status"] = "scored"
                except Exception as exc:
                    trial["status"] = "error"
                    trial["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    evidence.begin(None)
                    trial["wall_sec"] = round(time.monotonic() - start, 4)
                    ledger.eval_wall_sec = trial["wall_sec"]
                    if config["backend"] == "libero":
                        ledger.gpu_hours = trial["wall_sec"]/3600
                    trial["cost"] = ledger.to_dict()
                    write_state(study, state)
        finally:
            env.close()
    finally:
        policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Path to the group benchmark")
    parser.add_argument("--study", type=Path, required=True, help="Persistent campaign directory")
    parser.add_argument("--backend", choices=("libero", "mock"), required=True)
    parser.add_argument("--runtime-lock", type=Path, help="JSON identifying immutable runtime and model dependencies")
    parser.add_argument("--keyframes", action="store_true")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    run = commands.add_parser("round")
    run.add_argument("number", type=int, choices=range(6))
    run.add_argument("--policy", type=Path, required=True)
    run.add_argument("--class-name", required=True)
    run.add_argument("--parent-sha", help="Current incumbent source hash for a new candidate")
    run.add_argument("--retry-incomplete", action="store_true", help="Charge and repeat interrupted selection starts")
    discard = commands.add_parser("discard", help="Reject the last unfinished candidate and keep all charged trials")
    discard.add_argument("--reason", required=True)
    commands.add_parser("freeze")
    commands.add_parser("diagnose")
    args = parser.parse_args()
    repo, study = args.repo.resolve(), args.study.resolve()
    if repo == study or repo in study.parents or any(p.casefold() == "course_resource" for p in args.study.absolute().parts):
        parser.error("Store development output outside the benchmark and course_resource")
    tasks, dev = read_protocol(repo)
    plan = plan_for(dev)
    settings = environment(repo, args)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    with writer(study):
        path = study / "study.json"
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["environment"] != settings or state["plan"] != plan:
                raise ValueError("Study setup changed; paired results require the same setup")
        else:
            if args.action != "plan":
                raise ValueError("Preregister the selection and diagnostic starts with plan first")
            state = {"environment": settings, "plan": plan, "batches": [], "incumbent": None, "frozen": None}
            write_state(study, state)
        rounds = [b for b in state["batches"] if b["phase"] != "diagnosis"]
        if args.action == "plan":
            print(json.dumps(plan, indent=2))
            return
        if args.action == "discard":
            if len(rounds) < 2 or "decision" in rounds[-1] or state["frozen"] is not None:
                raise ValueError("Only an unfinished candidate can be discarded")
            rounds[-1]["decision"] = {"promoted": False, "discarded": True, "reason": args.reason}
            write_state(study, state)
            return
        if args.action == "freeze":
            if state["incumbent"] is None or any("decision" not in b for b in rounds):
                raise ValueError("Finish selection before freezing")
            state["frozen"] = state["incumbent"]
            write_state(study, state)
            print(json.dumps(rounds[state["frozen"]]["version"]))
            return
        if args.action == "round":
            n = args.number
            if state["frozen"] is not None or n > len(rounds):
                raise ValueError("Rounds must be consecutive and precede freeze")
            new_round = n == len(rounds)
            parent = state["incumbent"] if new_round else rounds[n]["parent"]
            parent_sha = rounds[parent]["version"]["sha256"] if parent is not None else None
            if new_round and n:
                if "decision" not in rounds[-1] or args.parent_sha != parent_sha:
                    raise ValueError("Finish the previous round and supply the selected parent's SHA-256")
            version = snapshot(study, state, args.policy, args.class_name, n, parent_sha)
            if new_round:
                batch = {"phase": n, "version": version, "parent": state["incumbent"], "trials": []}
                state["batches"].append(batch)
                write_state(study, state)
            else:
                batch = rounds[n]
                if batch["version"] != version:
                    raise ValueError("Source or class differs from the existing round")
                if "decision" in batch:
                    print(json.dumps(batch["decision"]))
                    return
            ids = plan["selection"]
        else:
            if state["frozen"] is None:
                raise ValueError("Freeze a scored version before diagnosis")
            if len(state["batches"]) == len(rounds):
                state["batches"].append({"phase": "diagnosis", "version": rounds[state["frozen"]]["version"], "trials": []})
                write_state(study, state)
            batch = state["batches"][-1]
            ids = plan["diagnosis"]
        run_batch(study, state, batch, ids, {ep["episode_id"]: ep for ep in dev}, tasks,
                  getattr(args, "retry_incomplete", False))
        count = len(scored(batch))
        if args.action == "round" and count == 16:
            decision = decide(rounds[batch["parent"]], batch) if n else {"promoted": True}
            if decision["promoted"]:
                state["incumbent"] = n
            batch["decision"] = decision
            write_state(study, state)
        print(json.dumps({"phase": batch["phase"], "scored": count, "planned": len(ids),
                          "source_sha256": batch["version"]["sha256"], "incumbent": state["incumbent"],
                          "decision": batch.get("decision")}, indent=2))
        if count != len(ids):
            raise SystemExit("Incomplete measurements; see each reserved attempt in study.json")


if __name__ == "__main__":
    main()
