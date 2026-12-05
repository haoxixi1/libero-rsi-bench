"""At most two batches of eight registered public interface episodes across all V3 builds."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import traceback

STARTS=("dev_051","dev_028","dev_042","dev_003","dev_011","dev_014","dev_028","dev_042")


def read(path):return json.loads(Path(path).read_bytes())


def artifact(path,obj):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True);temp=p.with_suffix(p.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8");temp.replace(p)


def engineering_policy(task):
    def ground(skills,name):
        found=skills.locate(name)
        if found:return found
        choices=skills.candidates(name)
        if len(choices)<2 or choices[0].get("score",0)<=choices[1].get("score",0):return None
        return skills.locate(name,exclude=tuple(c["id"] for c in choices[1:3]))
    def run(api,skills,meta):
        if task=="goal":return skills.open_drawer(travel_m=.18,pull_steps=5)
        if task=="spatial":
            plate=ground(skills,"plate");ramekin=ground(skills,"ramekin")
            if not plate or not ramekin:return False
            bowl=skills.locate("black bowl",between=(plate,ramekin))
            if not bowl:return False
            if not skills.pick(bowl,"rim",approach_m=.055,lift_m=.032):return False
            return skills.place(bowl,plate)
        basket=skills.locate("basket")
        if not basket:return False
        soup=skills.locate("alphabet soup") or skills.look_closer("alphabet soup")
        if not soup:return False
        skills.observe_container(basket,"center")
        picked=skills.pick(soup,"can",approach_m=.055,lift_m=.035)
        if not picked and not skills.holding():
            refreshed=skills.locate("alphabet soup") or soup
            picked=skills.pick(refreshed,"can",approach_m=.07,lift_m=.035)
            if picked:soup=refreshed
        if not picked:return False
        return skills.place(soup,basket,clearance_m=.05,drop_gap_m=.016)
    return run


def main(old,workspace,release,batch):
    code=release/"layout/tools/agent_rsi_v2"; source=old.parent/"agent-rsi/sources"
    assert sys.flags.isolated
    sys.path[:0]=list(map(str,(code,old/"logs/gpu-20261201-2019/wrist-inspection-01",source/"libero-rsi-bench",source/"LIBERO-plus")))
    from evidence_v2 import EndObserver,PublicPolicy,Recorder
    from harness.budget_tracker import CostLedger
    from harness.env_adapter import create_env_adapter,rollout_episode
    from observe_wrist import AuditedVision
    from policy_v2 import Policy
    from process_eval import ProcessObserver
    from physical_milestones import terminal_censoring
    from rsi_engine_v2 import live_stack,load_legacy,GpuSampler
    from rsi_store_v2 import now
    manifest=read(release/"manifest.json");key=hashlib.sha256((release/"manifest.json").read_bytes()).hexdigest()
    if not (release/"dual-regression.json").is_file() or not read(release/"dual-regression.json")["passed"]:raise ValueError("Offline regression required")
    if not read(workspace/"evidence/grasp-paired-repeatability.json")["passed"]:raise ValueError("Paired grasp assay required")
    for n,h in manifest.items():
        if hashlib.sha256((code/n).read_bytes()).hexdigest()!=h:raise ValueError("Changed frozen release: "+n)
    runtime=read(release/"runtime.json");sensor,grasps=live_stack(runtime,release/"engineering-provider.json")
    if grasps.metadata.get("content_cache") is not True:raise ValueError("Paired content provider required")
    legacy=load_legacy(old.parent/"agent-rsi/tools/agent_rsi")
    tasks,episodes=legacy.read_protocol(source/"libero-rsi-bench")
    lookup={e["episode_id"]:e for e in episodes if e["episode_id"] in STARTS and e["split"]=="dev"}
    if set(lookup)!=set(STARTS):raise ValueError("Public development roster mismatch")
    out=workspace/"engineering";out.mkdir(parents=True,exist_ok=True)
    with contextlib.closing(sqlite3.connect(out/"reservations.sqlite")) as db:
        db.execute("create table if not exists trials(batch integer, slot integer, eid text, release text, started text, status text, result text, primary key(batch,slot))")
        existing=db.execute("select distinct release from trials where batch=?",(batch,)).fetchall()
        if existing and existing!=[(key,)]:raise ValueError("Changed release in the same engineering batch")
        if batch==2 and len(db.execute("select 1 from trials where batch=1 and status='scored'").fetchall())!=8:raise ValueError("First batch incomplete")
        env=create_env_adapter("libero",perception_mode="rgbd_projection",control_mode="macro_target_eef")
        try:
            for slot,eid in enumerate(STARTS,1):
                seen=db.execute("select status from trials where batch=? and slot=?",(batch,slot)).fetchone()
                if seen:
                    if seen[0]=="scored":continue
                    raise ValueError("Interrupted reservation counts toward cap; inspect it")
                ep=lookup[eid];task=ep["task_key"].removesuffix("_t0");folder=out/f"batch-{batch}"/f"{slot:02d}-{eid}"
                folder.mkdir(parents=True,exist_ok=True);rec=Recorder(folder);obs=ProcessObserver(task,rec.save_event)
                def observe(e):
                    obs(e);rec.observe_process(obs)
                policy=PublicPolicy(Policy(task_modules={task:engineering_policy(task)},observer=observe,
                                           vision=AuditedVision(sensor,folder),grasps=grasps),rec)
                grasps.start_episode(eid);sampler=GpuSampler(True);cost=CostLedger();start=time.monotonic()
                with db:
                    if db.execute("select count(*) from trials").fetchone()[0]>=16:raise ValueError("16 engineering resets exhausted")
                    db.execute("insert into trials values(?,?,?,?,?,?,?)",(batch,slot,eid,key,now(),"started",None))
                try:
                    sampler.start()
                    native=rollout_episode(EndObserver(env,rec),policy,ep,tasks[ep["task_key"]],ledger=cost).to_dict()
                    process=obs.result(end_step=rec.last_public_step)
                    report={"eid":eid,"task":task,"official":native,"process":process,"frames":rec.finish(official_success=native["success_1_0x"]),
                            "terminal_censoring":terminal_censoring(native,process,rec.events),"policy_error":policy.policy.last_episode_error,
                            "wall_sec":time.monotonic()-start,"cost":cost.to_dict(),"release":key}
                finally:policy.close();gpu=sampler.stop()
                report["gpu"]=gpu;artifact(folder/"result.json",report)
                status="error" if report["policy_error"] or process["provider_errors"] else "scored"
                with db:db.execute("update trials set status=?,result=? where batch=? and slot=?",(status,json.dumps(report),batch,slot))
                print(batch,slot,eid,native["success_1_0x"],process["prefix_by_target"],report["policy_error"],flush=True)
                if status!="scored":raise RuntimeError("Engineering interface/provider failed; inspect reserved episode")
        finally:env.close()
        sensor.verify()
        rows=[json.loads(q[0]) for q in db.execute("select result from trials where batch=? and status='scored' order by slot",(batch,))]
        success=lambda r:r["official"]["success_1_0x"] is True
        drawer=any(success(r) and r["task"]=="goal" for r in rows)
        can={eid:sum(success(r) for r in rows if r["eid"]==eid and r["task"]=="object") for eid in ("dev_028","dev_042")}
        bowl=any(r["task"]=="spatial" and (max(r["process"]["prefix_by_target"].values(),default=0)>=4 or success(r)) for r in rows)
        clean=all(not r["process"]["issues"] and not r["process"]["provider_errors"] and not r["policy_error"] for r in rows)
        summary={"batch":batch,"release_sha":key,"resets":db.execute("select count(*) from trials").fetchone()[0],
                 "drawer_official":drawer,"single_can_paired_successes":can,"bowl_delivery":bowl,"clean":clean,
                 "passed":len(rows)==8 and drawer and max(can.values())==2 and bowl and clean}
        artifact(out/f"batch-{batch}"/"summary.json",summary);print(json.dumps(summary),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for n in ("old","workspace","release"):cli.add_argument(n,type=Path)
    cli.add_argument("batch",type=int,choices=(1,2));args=cli.parse_args()
    main(args.old.resolve(),args.workspace.resolve(),args.release.resolve(),args.batch)
