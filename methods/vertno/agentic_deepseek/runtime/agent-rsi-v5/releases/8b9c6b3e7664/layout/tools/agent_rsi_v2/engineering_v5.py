"""V5 public engineering trials; every reset is reserved before calling the official environment."""
from contextlib import closing
from pathlib import Path
import fcntl
import hashlib
import json
import sqlite3
import sys
import time

LIMIT = 26
FINAL_ROSTER = ["dev_089", "dev_079", "dev_028", "dev_004", "dev_089", "dev_051"]


def policy_for(task):
    """Exercise the shared tools, for qualification only. Never a seed or a model prompt."""
    def run(api, sk, meta):
        if task == "goal":
            return sk.open_drawer(travel_m=.18, pull_steps=5)
        if task == "spatial":
            rel = sk.rank_between("black bowl", "plate", "ramekin")
            if rel["status"] != "accepted":
                options = rel["candidates"]
                if options:
                    sk.inspect_instance(options[0]["second_id"], "ramekin")
                    rel = sk.rank_between("black bowl", "plate", "ramekin")
            if rel["status"] != "accepted":
                return False
            bowl, plate = rel["target_id"], rel["first_id"]
            opts = sk.grasp_options(bowl, "rim", approach_m=.055)
            if not opts:
                return False
            picked = sk.pick(bowl, "rim", approach_m=.055, lift_m=.040, grasp_rank=0)
            if not picked and len(opts)>1 and not sk.holding():
                cleared = sk.recover_grasp(bowl)
                fresh = sk.grasp_options(bowl, "rim", approach_m=.055)
                if fresh and (cleared or sk.last_status()["macros_remaining"]>3):
                    past = opts[0].get("rim_azimuth_deg")
                    if past is not None:
                        def distance(opt):
                            angle = opt.get("rim_azimuth_deg")
                            return -1 if angle is None else abs((angle-past+180)%360-180)
                        other = max(fresh, key=distance)
                        if distance(other)>=60:
                            picked = sk.pick(bowl,"rim",approach_m=.055,lift_m=.040,grasp_rank=other["rank"])
            return bool(picked and sk.place(bowl, plate))
        basket = sk.locate("basket")
        if not basket:
            return False
        if task == "object":
            soup = sk.locate("alphabet soup") or sk.look_closer("alphabet soup")
            if not soup:
                return False
            sk.observe_container(basket,"center")
            picked = sk.pick(soup,"can",approach_m=.055,lift_m=.035)
            if not picked and not sk.holding():
                soup = sk.locate("alphabet soup") or soup
                picked = sk.pick(soup,"can",approach_m=.07,lift_m=.035)
            return bool(picked and sk.place(soup,basket,clearance_m=.05,drop_gap_m=.016))
        surveyed = sk.observe_container(basket,"center")
        soup = sk.locate("alphabet soup")
        sauce = sk.locate("tomato sauce",exclude=(soup,) if soup else ())
        info = sk.container_report(basket,soup or sauce)
        if (not surveyed or not info.get("seen_floor") or info.get("two_equal_sites") is not True):
            side = info.get("next_survey_side") or "near"
            sk.observe_container(basket,side)
            sk.container_report(basket,soup or sauce)
        if not (soup or sauce):
            soup=sk.look_closer("alphabet soup")
            sauce=sk.locate("tomato sauce",exclude=(soup,) if soup else ())
            if not (soup or sauce):
                sauce=sk.look_closer("tomato sauce")
        first=soup or sauce
        if not first or not sk.pick(first,"can",approach_m=.055,lift_m=.035):
            return False
        # If the first observed position leaves room for two, reserve a second slot.
        # A confirmed single placement is still progress when a second site remains unobserved.
        info = sk.container_report(basket,first)
        if not sk.place(first,basket,reserve_slot=bool(info.get("two_equal_sites")),clearance_m=.05,drop_gap_m=.016):
            return False
        query="tomato sauce" if first==soup else "alphabet soup"
        other = sk.locate(query,exclude=(first,)) or sk.look_closer(query,exclude=(first,))
        if not other or not sk.pick(other,"can",approach_m=.055,lift_m=.035):
            return False
        return sk.place(other,basket,avoid=(first,),clearance_m=.05,drop_gap_m=.016)
    return run


def init(branch, tag):
    release=branch/"releases"/tag[:12]
    manifest=release/"manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=tag:
        raise ValueError("Incorrect complete release fingerprint")
    code=release/"layout/tools/agent_rsi_v2"
    common=branch.parent/"agent-rsi"
    sys.path[:0]=list(map(str,(code,common/"sources/libero-rsi-bench",common/"sources/LIBERO-plus")))
    for name,expected in json.loads(manifest.read_bytes()).items():
        if hashlib.sha256((code/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Changed release source: "+name)
    return release, common


def main(branch, tag, label, roster):
    release,common=init(branch,tag)
    from runtime_v5 import install
    install()
    from evidence_v2 import PublicPolicy, Recorder, EndObserver, snapshot
    from harness.env_adapter import create_env_adapter,rollout_episode
    from harness.budget_tracker import CostLedger
    from rsi_engine_v2 import live_stack,load_legacy,GpuSampler
    from rsi_store_v2 import preregister,now,immutable,encode
    from process_eval import ProcessObserver
    from physical_milestones import terminal_censoring
    from policy_v2 import Policy
    study=branch/"engineering"
    if not (branch/"evidence/cache-engineering.json").is_file():
        raise ValueError("Missing isolated engineering cache attestation")
    if not label.replace("-","").isalnum() or not roster:
        raise ValueError("Invalid public engineering batch")
    tasks,dev=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    plan=preregister(dev)
    public=set(eid for task_ids in plan["probe"].values() for eid in task_ids)
    if not set(roster)<=public:
        raise ValueError("Only registered public starts may be used for engineering")
    episodes={e["episode_id"]:e for e in dev if e["episode_id"] in public and e["split"]=="dev"}
    group=study/label
    group.mkdir(parents=True,exist_ok=True)
    with (study/"engineering.lock").open("a+") as lock, closing(sqlite3.connect(study/"reservations.sqlite")) as db:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        db.execute("create table if not exists trials(id integer primary key,tag text, label text, slot integer, eid text, status text, started text, ended text, unique(label,slot))")
        existing=db.execute("select count(*) from trials").fetchone()[0]
        if existing!=20 or label!="can-final" or list(roster)!=FINAL_ROSTER or db.execute("select 1 from trials where label=?",(label,)).fetchone():
            raise ValueError("Only the final registered six are available after the previous 20")
        if not (branch/"evidence/gemini-332-can-final.json").is_file() or not (branch/"reports/engineering-endpoint.json").is_file():
            raise ValueError("Missing original endpoint or prospective decision")
        immutable(group/"precommitted.json",encode({"release":tag,"roster":roster,"limit":LIMIT,"previous":existing,
                  "previous_limit":20,"revision":"Gemini review 332; wrist occlusion in cans; controls and same-start repeat"}).encode())
        sensor,grasps=live_stack(json.loads((release/"runtime.json").read_bytes()),group/"provider.json")
        env=create_env_adapter("libero",perception_mode="rgbd_projection",control_mode="macro_target_eef")
        try:
            for slot,eid in enumerate(roster):
                ep=episodes[eid];task=ep["task_key"].removesuffix("_t0")
                dest=group/(str(slot+1).zfill(2)+"-"+eid)
                dest.mkdir()
                rec=Recorder(dest)
                proc=ProcessObserver(task,rec.save_event)
                captured=set()
                def observe(event):
                    proc(event)
                    rec.observe_process(proc)
                    kind=event.get("kind")
                    if kind=="motion_check" and event.get("status")=="rejected":
                        kind="first_refusal"
                    if kind not in ("preclose_observation","grip_observation","lift","first_refusal","basket_survey") or kind in captured:
                        return
                    frame=next((v for v in reversed(rec.pair) if v["step"]==event.get("step")),None)
                    if frame is None:return
                    captured.add(kind)
                    evidence=dest/("public-"+kind)
                    snapshot(evidence,frame)
                    if "joint_pos" in frame:
                        import numpy as np
                        (evidence/"joints.json").write_text(json.dumps(np.asarray(frame["joint_pos"],float).tolist()))
                policy=PublicPolicy(Policy(task_modules={task:policy_for(task)},observer=observe,vision=sensor,grasps=grasps),rec)
                with db:
                    db.execute("insert into trials(tag,label,slot,eid,status,started) values(?,?,?,?,?,?)",
                               (tag,label,slot,eid,"started",now()))
                grasps.start_episode(eid)
                sampler=GpuSampler(True);cost=CostLedger();start=time.monotonic()
                try:
                    sampler.start()
                    native=rollout_episode(EndObserver(env,rec),policy,ep,tasks[ep["task_key"]],ledger=cost).to_dict()
                    process=proc.result(end_step=rec.last_public_step)
                    frames=rec.finish(official_success=native["success_1_0x"])
                    if rec.first_public is not None:
                        snapshot(dest/"initial",rec.first_public)
                    if rec.pair:
                        snapshot(dest/"last",rec.pair[-1])
                    policy_error=policy.policy.last_episode_error
                finally:
                    policy.close()
                    gpu=sampler.stop()
                status="error" if policy_error or process["provider_errors"] or process["issues"] else "scored"
                out={"eid":eid,"task":task,"release":tag,"status":status,"official":native,"policy_error":policy_error,
                     "process":process,"frames":frames,"terminal_censoring":terminal_censoring(native,process,rec.events),
                     "gpu":gpu,"cost":cost.to_dict(),"wall_seconds":time.monotonic()-start,
                     "commands_sha256":hashlib.sha256((dest/"commands.json").read_bytes()).hexdigest()}
                immutable(dest/"result.json",encode(out).encode())
                with db:
                    db.execute("update trials set status=?,ended=? where label=? and slot=?",(status,now(),label,slot))
                print(json.dumps({"eid":eid,"status":status,"standard":native["success_1_0x"],
                                  "extended":native["success_1_5x"],"prefix":process["prefix_by_target"],
                                  "error":policy_error,"steps":native["steps_taken"],"macros":native["macro_turns"]}),flush=True)
                if status!="scored":
                    raise ValueError("Engineering infrastructure error; see immutable trial result")
        finally:
            env.close()


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],sys.argv[4:])
