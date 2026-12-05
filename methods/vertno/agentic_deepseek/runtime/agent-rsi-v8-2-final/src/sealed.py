"""Evaluate frozen task modules on the official lock, audit each immutable round during the next."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
from threading import Event
from datetime import datetime, timezone

from runtime import ROOT, HERE, PREV, BASE, RETAINED, COMMON, adapter, read, write, write_once, digest, run, install
from harness.budget_tracker import OnlineBudgetGuard
from protocol.generate_splits import verify_lock

TASKS = ("spatial","object","goal","long")
FILES = ("surface.py","drawer.py","runtime.py","prepare.py","course-difficulty.patch","sealed.py")
STOP = Event()
RESULTS = ROOT/"results"
SNAPS = RESULTS/"rounds"
AUDITS = RESULTS/"audits"


def utc():
    return datetime.now(timezone.utc).isoformat()


def shared_stack():
    from study import verify_base, RELEASE, bootstrap_v7
    files = {f: digest(HERE/f) for f in FILES}
    files["loaded_course_adapter"] = digest(Path(adapter.__file__))
    files.update({"prior/"+f:digest(PREV/"src"/f) for f in ("drawer.py","runtime82.py")})
    for name in ("policy_v2","rsi_engine_v2","evolution_v3","skills_v2","scene","robot","skill_interface",
                 "capture_repair","feedback","placement_receipt","policy_language","seeded_grasp_client"):
        import sys
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod,"__file__",None):
            files["import/"+name] = digest(Path(mod.__file__))
    return {"files":files,"v81":verify_base(),"services":bootstrap_v7.runtime(RELEASE)}


def freeze(path):
    install()
    write_once(ROOT/"model/fixed-agent.json", BASE.read_bytes())
    write_once(ROOT/"model/final-rsi.json", path.read_bytes())
    fixed = read(BASE)
    rsi = read(path)
    for name in ("spatial","object"):
        assert fixed[name] == rsi[name]
    assert set(fixed) == set(rsi) == set(TASKS)
    modules = {}
    for task in TASKS:
        def fingerprint(bundle):
            return sha256(json.dumps(bundle[task], ensure_ascii=False, sort_keys=True,
                                     separators=(",",":")).encode()).hexdigest()
        modules[task] = {"agent":fingerprint(fixed),"rsi":fingerprint(rsi),"shared":fixed[task]==rsi[task]}
    write(RESULTS/"sealed-freeze.json", {"agent":digest(BASE),"rsi":digest(path),"modules":modules,
          "shared_stack":shared_stack(),"schedule":"four ID task rounds; each OOD task in two consecutive half-task rounds",
          "share_basis":"Identical complete task module including helper and identical routing, runtime, sensors and scenario.",
          "hotfix":"Preserve failed attempts. Start both arms at the first affected round after an approved technical repair."})
    return read(RESULTS/"sealed-freeze.json")


def stream_roster():
    frozen = read(RESULTS/"sealed-freeze.json")
    assert digest(ROOT/"model/fixed-agent.json") == frozen["agent"]
    assert digest(ROOT/"model/final-rsi.json") == frozen["rsi"]
    repo = COMMON/"sources/libero-rsi-bench/protocol"
    taskfile = read(repo/"tasks_manifest.json")
    lock = read(repo/"splits.lock.json")
    verify_lock(lock)
    guard = OnlineBudgetGuard(max_online_episodes=int(taskfile["budgets"]["online_dev_episodes_total"]),
                              sealed_log_path=RESULTS/"sealed_reads.log")
    rounds = []
    for split, size in (("sealed_id",25),("sealed_ood",14)):
        rows = lock["splits"][split]
        guard.check_split_access(split, allow_unseal=True, policy_id="V82B-paired-frozen",
                                 sealed_sha256=lock["sealed_sha256"],num_episodes=len(rows))
        for task in TASKS:
            group = [r for r in rows if r["task_key"] == task+"_t0"]
            assert len(group) == (25 if split=="sealed_id" else 28)
            for i in range(0,len(group),size):
                rounds.append((split,task,group[i:i+size]))
    all_ids = [r["episode_id"] for _,_,batch in rounds for r in batch]
    assert len(set(all_ids)) == len(all_ids) == 212
    write(RESULTS/"official-roster.json", {"sealed_sha256":lock["sealed_sha256"],
          "rounds":[{"number":i,"split":s,"task":t,"episodes":rows} for i,(s,t,rows) in enumerate(rounds,1)]})
    return rounds, taskfile["tasks"], frozen


def observed_cameras():
    from evidence_v2 import Recorder
    from evidence_v2 import PublicPolicy
    from rsi_store_v2 import Ledger
    import policy_v2
    if getattr(Recorder,"_sealed_camera_receipts",False):
        return
    original = Recorder.frame
    reserve = Ledger.reserve
    public_init = PublicPolicy.__init__
    frozen_router = policy_v2.task_for_instruction
    router_source_sha = digest(Path(policy_v2.__file__))
    def with_dispatch_receipt(self, policy, recorder):
        public_init(self, policy, recorder)
        episode = policy.run_episode
        def observed_episode(*args, **kwargs):
            # Profile only until the original router first returns in this episode's worker.
            # This records the value that the actual frozen program used, including None.
            before = sys.getprofile()
            def on_event(frame, event, value):
                if before is not None:
                    before(frame, event, value)
                if event=="return" and frame.f_code is frozen_router.__code__:
                    sys.setprofile(before)
                    sentence = frame.f_locals.get("instruction")
                    write(recorder.folder/"public-dispatch.json",{
                        "source_sha256":router_source_sha,"returned":value,
                        "instruction_sha256":sha256(str(sentence).encode()).hexdigest()})
            sys.setprofile(on_event)
            try:
                return episode(*args, **kwargs)
            finally:
                sys.setprofile(before)
        policy.run_episode = observed_episode
    def frame(self, obs):
        if self.folder and obs.get("step")==0 and not (self.folder/"evaluation-input.json").exists():
            def dims(key):
                return {str(k):list(getattr(v,"shape",())) or __import__("numpy").shape(v)
                        for k,v in (obs.get(key) or {}).items()}
            write(self.folder/"evaluation-input.json", {"instruction":obs.get("instruction"),"images":dims("images"),
                  "depth":dims("depth"),"intrinsics":dims("camera_intrinsics"),"extrinsics":dims("camera_extrinsics")})
        return original(self,obs)
    def guarded(self,*args,**kwargs):
        if STOP.is_set():
            raise RuntimeError("Earlier round failed verification; leaving current attempt intact")
        return reserve(self,*args,**kwargs)
    Recorder.frame = frame
    PublicPolicy.__init__ = with_dispatch_receipt
    Ledger.reserve = guarded
    Recorder._sealed_camera_receipts = True


def summaries(label, ids):
    path = ROOT/"runs"/label
    with closing(sqlite3.connect((path/"campaign.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory = sqlite3.Row
        raw = db.execute("SELECT id,eid,status,result FROM trials ORDER BY slot").fetchall()
    if [r["eid"] for r in raw] != ids or any(r["status"]!="scored" for r in raw):
        raise RuntimeError("Incomplete roster "+label)
    rows = []
    for row in raw:
        read_input = None
        res = json.loads(row["result"])
        d = path/"trials"/str(row["id"])
        receipt = d/"evaluation-input.json"
        if receipt.exists():
            read_input = read(receipt)
        route = d/"public-dispatch.json"
        rows.append({"native":res["official"], "policy_error":res.get("policy_error"),
                     "provider_errors":res["process"].get("provider_errors"),"input":read_input,
                     "public_dispatch":read(route) if route.is_file() else None,
                     "folder":str(d.relative_to(ROOT)), "wall_sec":res.get("wall_sec")})
    return rows


def runner(number, spec, tasks, frozen, attempt):
    split, task, batch = spec
    stem = f"test-{number:02d}-a{attempt:02d}"
    eps = {r["episode_id"]:r for r in batch}
    ids = list(eps)
    a = stem+"-agent"
    run(a, ids, ROOT/"model/fixed-agent.json", eps, tasks)
    agent = summaries(a,ids)
    same = frozen["modules"][task]["shared"]
    # On a language perturbation the physical policy dispatches from the public instruction.
    # Share only if the actually dispatched code also matches for every start in the round.
    import policy_v2
    for row in agent:
        if row["input"]:
            routed = policy_v2.task_for_instruction(row["input"]["instruction"])
            if routed and not frozen["modules"][routed]["shared"]:
                same = False
    if same:
        rsi = agent
    else:
        r = stem+"-rsi"
        run(r, ids, ROOT/"model/final-rsi.json", eps, tasks)
        rsi = summaries(r,ids)
    path = SNAPS/(stem+".json")
    write(path, {"number":number,"attempt":attempt,"split":split,"task":task,"started_roster":ids,
                 "official_specs_sha":sha256(json.dumps(batch,sort_keys=True).encode()).hexdigest(),
                 "pairing":"identical_code_shared_rollout" if same else "independent_paired_rollouts",
                 "agent":agent,"rsi":rsi,"frozen_sha":digest(RESULTS/"sealed-freeze.json"),
                 "runtime_sha":digest(ROOT/"course-fixed/harness/env_adapter.py")})
    print("SNAPSHOT",utc(),path.name,flush=True)
    return path


def verify_snapshot(path, spec, tasks):
    data = read(path)
    split, task, batch = spec
    cfg = tasks[task+"_t0"]
    faults, abstentions = [], []
    import policy_v2
    checked = set()
    for side in ("agent","rsi"):
        ids = [r["native"]["episode_id"] for r in data[side]]
        if ids != [r["episode_id"] for r in batch]:
            faults.append(side+" incorrect episode roster")
        for r, expected in zip(data[side],batch):
            if r["folder"] in checked:
                continue
            checked.add(r["folder"])
            n, view = r["native"], r["input"]
            eid = expected["episode_id"]
            def issue(reason):
                faults.append(eid+" "+side+" "+reason)
            if (n["split"],n["task_key"],n["ood_axis"]) != (split,expected["task_key"],expected["ood_axis"]):
                issue("native scenario mismatch")
            steps, macros, end = n["steps_taken"],n["macro_turns"],n["sustained_success_step"]
            if not 0 < steps <= cfg["extended_steps"] or not 0 <= macros <= cfg["max_macro_turns"]:
                issue("official motion budget or step range")
            if n["success_1_0x"] != (end is not None and end <= cfg["standard_steps"]) or n["success_1_5x"] != (end is not None and end <= cfg["extended_steps"]):
                issue("inconsistent native flags")
            if r["policy_error"] or r["provider_errors"]:
                issue("policy or service exception "+str((r["policy_error"],r["provider_errors"])))
            if not view or not isinstance(view.get("instruction"),str) or not view["instruction"].strip():
                issue("missing public instruction")
            elif any(not view[k].get("agentview") or not (view[k].get("wrist") or view[k].get("robot0_eye_in_hand"))
                     for k in ("images","depth","intrinsics","extrinsics")):
                issue("missing public RGB-D or calibrated camera keys")
            elif macros == 0:
                events = ROOT/r["folder"]/"measurements.jsonl"
                seen = set()
                if events.exists():
                    seen = {json.loads(l).get("kind") for l in events.read_bytes().splitlines()}
                witness = r.get("public_dispatch")
                valid_witness = (isinstance(witness,dict) and "returned" in witness and
                    witness.get("source_sha256")==digest(Path(policy_v2.__file__)) and
                    witness.get("instruction_sha256")==sha256(view["instruction"].encode()).hexdigest())
                if not valid_witness:
                    issue("zero macros without an authenticated public dispatch receipt")
                elif (witness["returned"] is None and expected["ood_axis"]=="language_instruction" and
                      steps==cfg["extended_steps"] and end is None and not n["success_1_0x"] and
                      not n["success_1_5x"] and not r["policy_error"] and not r["provider_errors"] and
                      "skill_receipt" not in seen):
                    abstentions.append({"episode":eid,"side":side,"reason":"unrecognized public instruction; frozen router returned None; native failure counts"})
                elif not witness["returned"] or "skill_receipt" not in seen:
                    issue("zero macros without an executable public decision")
                else:
                    abstentions.append({"episode":eid,"side":side,"reason":"policy called public perception/actions and abstained"})
            for rel in ("commands.json","window.json"):
                if not (ROOT/r["folder"]/rel).is_file():
                    issue("missing "+rel)
    audit = AUDITS/path.name
    report = {"round":data["number"],"attempt":data["attempt"],"snapshot_sha":digest(path),"checked_utc":utc(),
              "physical_runs":len(checked),"paired_rows":2*len(batch),"faults":faults,"zero_macro_review":abstentions}
    if not audit.exists():
        write(audit,report)
    if faults:
        STOP.set()
        raise RuntimeError(f"Hard fault in round {data['number']}: {faults[:5]}")
    print("AUDITED",utc(),path.name,len(checked),"actual rollouts",flush=True)


def sealed(start=1, attempt=1):
    from runtime import install
    install()
    frozen = read(RESULTS/"sealed-freeze.json")
    current = shared_stack()
    originally = frozen["shared_stack"]
    if current != originally:
        repair = read(RESULTS/f"technical-fix-a{attempt:02d}.json")
        assert repair["from_round"] == start and repair["current_stack"] == current and repair["base_freeze_sha"] == digest(RESULTS/"sealed-freeze.json")
    observed_cameras()
    rounds, tasks, frozen = stream_roster()
    roster = read(RESULTS/"official-roster.json")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        active = start
        try:
            for number in range(start, len(rounds)+1):
                active = number
                if pending and pending.done():
                    pending.result()
                snap = runner(number, rounds[number-1], tasks, frozen, attempt)
                if pending:
                    pending.result()
                pending = pool.submit(verify_snapshot, snap, rounds[number-1], tasks)
            if pending:
                pending.result()
        except Exception as exc:
            STOP.set()
            first = active
            if pending:
                try:
                    pending.result()
                except Exception:
                    prior = [read(p)["round"] for p in AUDITS.glob(f"*-a{attempt:02d}.json") if read(p)["faults"]]
                    if prior:
                        first = min(prior)
            dest = RESULTS/f"interruption-a{attempt:02d}.json"
            if not dest.exists():
                write(dest, {"first_affected_round":first,"active_round":active,"reason":str(exc),"utc":utc()})
            raise
    selected = []
    for number in range(1,len(rounds)+1):
        valid = [p for p in sorted(AUDITS.glob(f"test-{number:02d}-a*.json")) if not read(p)["faults"]]
        if not valid:
            raise RuntimeError("Missing approved snapshot")
        receipt = read(valid[-1])
        snap = SNAPS/valid[-1].name
        assert digest(snap) == receipt["snapshot_sha"]
        selected.append(read(snap))
    tally = {}
    axes = {}
    physical = 0
    for chunk in selected:
        split, task = chunk["split"], chunk["task"]
        physical += len(chunk["agent"])*(1 if chunk["pairing"]=="identical_code_shared_rollout" else 2)
        for side in ("agent","rsi"):
            overall = tally.setdefault(split,{}).setdefault(task,{}).setdefault(side,[0,0,0])
            for row in chunk[side]:
                n = row["native"]
                ax = axes.setdefault(split,{}).setdefault(n["ood_axis"] or "none",{}).setdefault(side,[0,0,0])
                for counters in (overall,ax):
                    counters[0] += n["success_1_0x"]
                    counters[1] += n["success_1_5x"]
                    counters[2] += 1
    assert sum(len(s["agent"])+len(s["rsi"]) for s in selected)==424
    write(RESULTS/"final-test.json", {"scored_policy_episode_pairs":424,"physical_episodes":physical,
          "rounds":[{"number":s["number"],"attempt":s["attempt"],"pairing":s["pairing"]} for s in selected],
          "by_task":tally,"by_axis":axes,"counts_order":["standard","extended","episodes"],
          "official_sealed_sha256":roster["sealed_sha256"]})
    print("COMPLETE",utc(),physical,"physical runs, 424 policy-episode scores",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--policy",type=Path,default=RETAINED)
    parser.add_argument("--start",type=int,default=1)
    parser.add_argument("--attempt",type=int,default=1)
    args = parser.parse_args()
    with (ROOT/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action == "freeze":
            freeze(args.policy)
        else:
            sealed(args.start,args.attempt)
