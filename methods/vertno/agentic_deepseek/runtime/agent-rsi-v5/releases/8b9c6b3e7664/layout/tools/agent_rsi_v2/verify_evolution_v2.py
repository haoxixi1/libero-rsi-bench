"""Offline, repeatable checks of the V2 engine. Full mode uses the group's mock and normal CLI parser."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def expect_error(fn):
    try:fn()
    except (ValueError,RuntimeError,FileExistsError,TypeError,SyntaxError):return
    raise AssertionError("The invalid operation was accepted")


def unit(args,work):
    from process_eval import ProcessObserver, evaluate
    from policy_review_v2 import TASKS, apply_edit, checksum, review
    from rsi_store_v2 import Ledger, compare_official_task, compare_process
    from rsi_engine_v2 import PinnedVision, gate_b, update_circuit, real_runtime
    from preflight_lock import BACKEND, VISION_WEIGHTS
    from evidence_v2 import Recorder
    import numpy as np
    from PIL import Image
    for task in TASKS: review((HERE/("task_"+task+".py")).read_bytes())
    src="def run(api, skills, task_meta):\n    target = skills.locate('basket')\n    return target\n"
    for invalid in (src.replace("return target","api.__dict__"),src.replace("return target","return skills.observer"),
                    src.replace("return target","return task_meta['episode_id']"),src.replace("return target","while True: pass"),
                    "import os\n"+src,src.replace("return target","skills.locate = target")):
        expect_error(lambda invalid=invalid:review(invalid))
    req={"task":"object","parent_sha256":checksum(src.encode()),"expected_stage":"S1","hypothesis":"Look for the can",
         "edits":[{"old":"'basket'","new":"'alphabet soup'"}]}
    assert "'alphabet soup'" in apply_edit(src,req,"object")[0]
    expect_error(lambda:apply_edit(src,dict(req,parent_sha256="0"*64),"object"))

    tid="can-1";query="alphabet soup";hull=[[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]]
    identity={"kind":"identity","candidate_ids":[tid],"method":"vision","center_xyz":[0,0,.04],"evidence":{"readings":{tid:{"product":query,"visible_words":"Alphabet Soup"}}}}
    contact={"kind":"contact","eef_xyz":[0,0,.04],"goal_xyz":[0,0,.04],"goal_quat_xyzw":[0,0,0,1],
             "eef_quat_xyzw":[0,0,0,1],"path_clear":True,"ik_checked":True}
    lift={"kind":"lift","object_before_xyz":[0,0,.04],"object_after_xyz":[0,0,.08],"eef_before_xyz":[0,0,.05],
          "eef_after_xyz":[0,0,.09],"table_z_m":0.,"same_id":True,"wrist_between":True,"contact_verified":True,
          "closed_wrist":True,"opening_m":.045,"below_interval_m":[.018,.023],"source_bottom_z":.002}
    delivery={"kind":"delivery","container_id":"basket","object_xy":[0,0],"eef_xyz":[0,0,.13],"goal_xyz":[0,0,.13],
              "container_hull_xy":hull,"bottom_gap_interval_m":[.005,.012],"object_radius_m":.02,"container_margin_m":.05,
              "safe_to_open":True,"opening_path_clear":True,"wrist_before_open":True}
    released={"kind":"release","container_id":"basket","jaws_opened":True,"grasp_confirmed":True,
              "target_residual_m":.001,"opening_before_m":.045,"opening_after_m":.08}
    settled={"kind":"settled","container_id":"basket","object_xyz":[0,0,.1],"container_hull_xy":hull,"object_bottom_interval_z":[.011,.016],
             "container_z_range":[.01,.06],"retreat_eef_xyz":[0,0,.19],"same_id":True,"released":True,"object_radius_m":.02,
             "container_margin_m":.05,"object_boundary_margin_q03_m":.015,"gripper_opening_m":.08,
             "release_step":4,"release_eef_xyz":[0,0,.13],"release_object_xyz":[0,0,.10],
             "prior_support_sample":{"step":4,"xyz":[0,0,.1],"bottom_interval":[.011,.016],
                                     "support_z":.01,"margin":.05,"boundary":.015,"local_floor":True},
             "local_support_visible":True,"visible_settled":True}
    rows=[identity,contact,lift,delivery,released,settled]
    def feed(watch,items,query=query,tid=tid,start=0):
        for step,e in enumerate(items,start):
            watch(dict(e,query=query,track_id=tid,step=e.get("step",step)))
        return watch.result()
    assert feed(ProcessObserver("object"),rows)["progress_units"]==5
    assert feed(ProcessObserver("object"),rows[:2]+[dict(lift,wrist_between=None)]+rows[3:])["progress_units"]==2
    assert feed(ProcessObserver("object"),[dict(identity,evidence={"readings":{tid:{"product":query,"visible_words":"red tin"}}})]+rows[1:])["progress_units"]==0
    assert feed(ProcessObserver("object"),rows[:3]+[dict(delivery,object_radius_m=.08)]+rows[4:])["progress_units"]==3
    assert feed(ProcessObserver("object"),rows[:5]+[dict(settled,container_id="wrong")])["progress_units"]==4
    assert feed(ProcessObserver("object"),rows[:5]+[dict(settled,prior_support_sample=None)])["progress_units"]==4
    assert feed(ProcessObserver("object"),rows[:5]+[dict(settled,prior_support_sample=dict(settled["prior_support_sample"],step=5))])["progress_units"]==4
    assert feed(ProcessObserver("object"),rows[1:])["first_failure"]["stage"]==1
    watch=ProcessObserver("long")
    feed(watch,[identity])
    other="can-2";otherid=dict(identity,candidate_ids=[other],evidence={"readings":{other:{"product":query,"visible_words":"ABC SOUP"}}})
    feed(watch,[otherid],tid=other,start=1)
    assert feed(watch,[identity],query="tomato sauce",start=2)["issues"][0]["kind"]=="duplicate_target_id"
    assert feed(ProcessObserver("object"),rows+[{"kind":"release","grasp_confirmed":True,"target_residual_m":.2015}])["issues"][0]["kind"]=="unsafe_release"
    bowl=dict(identity,query="black bowl",track_id="bowl",candidate_ids=["bowl"],center_xyz=[.5,0,.05],
              evidence={"anchors":["plate","rame"],"anchor_queries":["plate","ramekin"],"anchor_centers":[[0,0,0],[1,0,0]],"candidate_centers":{"bowl":[.5,0,.05]}})
    assert evaluate(1,bowl,{})=="PASS" and evaluate(1,dict(bowl,center_xyz=[2,0,.05]),{})=="FAIL"
    handle=dict(identity,candidate_ids=["lower","handle","upper"],center_xyz=[.02,0,.10],
                evidence={"other_handle_ids":["lower","upper"],"anchor_centers":[[.02,0,.05],[.02,0,.15]],
                          "cabinet_id":"cab","outward_unit":[1,0,0],"front_plane_point":[0,0,.1]})
    def drawer_samples(released):
        travel=[0,.01,.095]+([.095,.095] if released else [])
        steps=list(range(2,2+len(travel)))
        return {"kind":"drawer_settled" if released else "drawer_motion","step":steps[-1],"cabinet_id":"cab",
                "handle_id":"handle","outward_unit":[1,0,0],"relative_xyz":[[v,0,0] for v in travel],
                "eef_positions":[[v+(.035 if i==4 else 0),.2,.1] for i,v in enumerate(travel)],"steps":steps,
                "anchor_ids":["lower","upper"],"anchors_xyz":[handle["evidence"]["anchor_centers"]]*len(travel),
                "handle_xyz":[[.02+v,0,.1] for v in travel],"front_plane_points":[[0,0,.1]]*len(travel),
                "jaw_openings":[.04,.04,.04]+([.08,.08] if released else []),"released":released,
                "post_release_index":3 if released else None}
    drawer=drawer_samples(False)
    assert feed(ProcessObserver("goal"),[handle,contact,drawer,drawer_samples(True)],
                query="middle drawer handle",tid="handle")["progress_units"]==5
    assert feed(ProcessObserver("goal"),[handle,contact,dict(drawer,relative_xyz=[[0,0,0]]*3)],
                query="middle drawer handle",tid="handle")["progress_units"]==2
    assert feed(ProcessObserver("goal"),[handle,contact,dict(drawer,steps=[2,2,2])],
                query="middle drawer handle",tid="handle")["progress_units"]==2

    ledger_dir=work/"budget";ledger_dir.mkdir();ledger=Ledger(ledger_dir)
    def reserve(slot,retry=False):
        return ledger.reserve("probe",slot,{"episode_id":f"d{slot}"},"object","m","b",retry)
    assert reserve(0)==1 and reserve(0) is None
    ledger.close()
    ledger=Ledger(ledger_dir)
    assert ledger.trials("probe")[0]["status"]=="started" and reserve(0) is None and reserve(0,True)==2
    ledger.finish(2,{},error="deliberate failure");assert reserve(0,True)==3
    ledger.finish(3,{});assert reserve(0,True) is None and ledger.count()==3
    def race(_):
        db=Ledger(ledger_dir)
        try:return db.reserve("probe",1,{"episode_id":"d1"},"object","m","b")
        finally:db.close()
    with ThreadPoolExecutor(max_workers=5) as pool:
        assert sum(v is not None for v in pool.map(race,range(5)))==1
    for s in range(2,446):reserve(s)
    assert ledger.count()==448
    expect_error(lambda:reserve(446));ledger.close()

    def fake(eid,t,success,n=0,issue=False):
        return {"eid":eid,"task":t,"status":"scored","result":{"official":{"success_1_0x":success},
                "process":{"progress_units":n,"issues":["unsafe"] if issue else []}}}
    old=[fake(i,"object",i==0) for i in range(16)]
    new=[fake(i,"object",i in [0,4]) for i in range(16)]
    assert compare_official_task(old,new,list(range(16)),"object")["delta"]==1
    new[0]=fake(0,"object",False)
    swap=compare_official_task(old,new,list(range(16)),"object")
    assert (swap["delta"],swap["gained_starts"],swap["lost_starts"])==(0,1,1)
    expect_error(lambda:compare_official_task(old,new[:-1],list(range(16)),"object"))
    expect_error(lambda:compare_official_task(old,new,list(range(16)),"spatial"))
    old=[fake(i,"object",False) for i in range(8)]
    new=[fake(i,"object",False,i<2) for i in range(8)]
    assert compare_process(old,new,list(range(8)))["retained"]
    assert not compare_process(old,new[1:],list(range(8)))["retained"]
    new[0]=fake(0,"object",False,2,True)
    assert not compare_process(old,new,list(range(8)))["retained"]
    state={"circuit":{"blocked":False,"key":None,"consecutive":0}}
    update_circuit(state,["vision"]);update_circuit(state,["vision"]);assert state["circuit"]["blocked"]
    expect_error(lambda:real_runtime(None,None))
    assert not gate_b([],"libero")["passed"]
    manifest={"schema":"air5023-vision-lock-v1",
              "settings":{"name":"offline test fixture","segmentation":"sam3.1-still","reader":"managed-llama-server",
                          "input_shape_hw":[256,256],"retina_masks":True,"device":"cuda:0"},
              "artifacts":{name:{"sha256":value} for name,value in VISION_WEIGHTS.items()}}
    fingerprint="sha256:"+checksum(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode())
    class FixtureClient:
        def health(self):return {"status":"ready","attestation":"content-locked","backend":BACKEND,"provider_fingerprint":fingerprint}
        def provider_lock(self):return {"provider_fingerprint":fingerprint,"lock":manifest}
        def analyze(self,*args):return {"provider_fingerprint":"changed"}
    vision=PinnedVision(FixtureClient(),fingerprint);vision.verify(work/"oracle-lock.json")
    expect_error(lambda:vision.analyze({}))
    expect_error(lambda:PinnedVision(FixtureClient(),"wrong").verify(work/"oracle-lock.json"))

    # The benchmark uses 'wrist' for pixels and 'robot0_eye_in_hand' for its reset calibration.
    camdir=work/"camera"/"trials"/"1";rec=Recorder(camdir)
    for step in (12,20):
        rgb=np.zeros((8,8,3),np.uint8)+step
        obs={"images":{"agentview":rgb,"wrist":rgb+1},"depth":{"agentview":np.full((8,8),.34),"wrist":np.full((8,8),.91)},
             "camera_intrinsics":{"agentview":np.eye(3),"robot0_eye_in_hand":np.eye(3)*2},
             "camera_extrinsics":{"agentview":np.eye(4),"robot0_eye_in_hand":np.eye(4)*3},"step":step}
        rec.frame(obs)
    rec.save_pair()
    rec.frame(dict(obs,step=29));frames=rec.finish()
    for side,step in (("before",12),("after",20)):
        loc=camdir/side;m=json.loads((loc/"public.json").read_text())
        assert set(frames[side]["views"])=={"agentview","wrist"} and frames[side]["step"]==step
        assert m["camera_source_keys"]["camera_extrinsics_wrist"]=="robot0_eye_in_hand" and not m["wrist_calibration_is_dynamic_ground_truth"]
        assert np.asarray(Image.open(loc/"wrist.png"))[0,0,0]==step+1
        with np.load(loc/"geometry.npz") as g:
            assert np.allclose(g["depth_wrist"],.91) and np.allclose(g["camera_extrinsics_wrist"],np.eye(4)*3)
    first=Recorder(camdir.parent/"2");first.frame(dict(obs,step=0));first.save_pair()
    assert first.waiting_for_after and not first.frames
    first.frame(dict(obs,step=8));assert first.finish()["after"]["step"]==8 and first.selection=="first_measured_failure"
    from feedback_v2 import export_feedback
    from deepseek_v2 import patch_input, run as request_run, parser as request_parser
    sample={"id":1,"task":"object","status":"scored","result":{"official":{"success_1_0x":False,"steps_taken":20,"macro_turns":2},
            "instruction":"find the soup","process":feed(ProcessObserver("object"),rows[:2]),"frames":frames,"frame_selection":rec.selection}}
    arg={"task":"object","parent":"sample","parent_sha":checksum(src.encode()),"source":src,"rows":[sample]}
    fb=work/"synthetic-feedback"
    body=export_feedback(work/"camera",fb,**arg)
    assert len(body["attachments"])==4 and len(patch_input(fb/"feedback.json")[1])==4
    invalid=dict(req,edits=[{"old":"return target","new":"return skills.nonpublic()"}])
    reply_path=work/"malformed-response.json"
    reply_path.write_text(json.dumps({"id":"fixture-rejection","model":"offline-fixture","usage":{"total_tokens":17},
        "choices":[{"finish_reason":"stop","message":{"content":json.dumps(invalid)}}]}))
    rejected=work/"rejected-request"
    expect_error(lambda:request_run(request_parser().parse_args(["--out",str(rejected),"--replay-response",str(reply_path),"patch","--feedback",str(fb/"feedback.json")])))
    assert json.loads((rejected/"completion.json").read_text())["usage"]["total_tokens"]==17
    assert not (rejected/"receipt.json").exists()
    (fb/body["attachments"][0]["file"]).write_bytes(b"changed")
    expect_error(lambda:patch_input(fb/"feedback.json"))
    return ["four module AST checks","public progress, uncertainty, footprint, semantic IDs and signed drawer motion","concurrent/resumed ledger, 448 hard cap",
            "paired promotion / exploration, safety regression, two-provider circuit","both camera grids, calibration aliases, first-failure lock"]


def fault_recovery(args,work):
    from rsi_engine_v2 import parser,run_cli,EmptyVision,load_legacy
    from rsi_store_v2 import Ledger
    fixture=work/"fault-study"
    base=["--repo",str(args.repo),"--v1-tools",str(args.v1_tools),"--study",str(fixture)]
    def cli(*args):return run_cli(parser().parse_args(base+list(args)))
    cli("init","--backend","mock","--seed-dir",str(HERE))
    from harness import env_adapter
    def fault(env,policy,ep,task,*,ledger):
        env.reset_episode(ep,task)
        raise RuntimeError("Injected post-reset failure")
    with patch.object(env_adapter,"rollout_episode",fault):
        expect_error(lambda:cli("smoke"))
    assert cli("status")["reserved_resets"]==1
    assert cli("smoke")["scored"]==7 and cli("status")["reserved_resets"]==8
    with load_legacy(args.v1_tools).writer(fixture):
        assert cli("status")["reserved_resets"]==8
        expect_error(lambda:cli("smoke"))
    assert cli("--retry-incomplete","smoke")["scored"]==8 and cli("status")["reserved_resets"]==9
    db=Ledger(fixture,readonly=True)
    try:
        history=list(db.db.execute("SELECT status,attempt FROM trials WHERE phase='smoke' AND slot=0 ORDER BY id"))
        assert [tuple(r) for r in history]==[("error",1),("scored",2)]
    finally:db.close()
    with patch.object(EmptyVision,"analyze",side_effect=RuntimeError("Injected disconnected vision service")):
        expect_error(lambda:cli("baseline"))
        expect_error(lambda:cli("baseline"))
        assert cli("status")["circuit"]["blocked"] and cli("status")["reserved_resets"]==11
        expect_error(lambda:cli("baseline"));assert cli("status")["reserved_resets"]==11
    cli("reset-circuit","--reason","Offline fixture provider restored")
    assert not cli("status")["circuit"]["blocked"]
    return "post-reset error, default resume, explicit retry, read during active writer, two-failure circuit"


def lineage(args,work):
    from rsi_engine_v2 import parser,run_cli,run_round,load_legacy
    from rsi_store_v2 import Ledger,load_bundle,encode,atomic
    from policy_review_v2 import checksum
    study=work/"ancestry"
    base=["--repo",str(args.repo),"--v1-tools",str(args.v1_tools),"--study",str(study)]
    run_cli(parser().parse_args(base+["init","--backend","mock","--seed-dir",str(HERE),
                                     "--focus-order","object,object,spatial,object"]))
    db=Ledger(study)
    try:
        state=db.get_state();state["gate_b"]={"passed":False,"mock_schedule_rehearsed":True}
        tasks,dev=load_legacy(args.v1_tools).read_protocol(args.repo);episodes={e["episode_id"]:e for e in dev}
        def batch(ledger,state,phase,ids,bundle,episodes,tasks,args):
            hashes,_=load_bundle(study,bundle);n=int(phase[1:3]) if phase.startswith("r") else 0
            for i,eid in enumerate(ids):
                ep=episodes[eid];t=ep["task_key"].removesuffix("_t0")
                success=phase.endswith("v") and ((ep["init_state_id"]==0 and n in (3,4)) or
                                                  (n==5 and ep["init_state_id"] in (0,2)))
                depth=1 if phase.endswith("p") and n in (1,3) else 0
                ident=ledger.reserve(phase,i,ep,t,hashes[t],bundle)
                issues=["unsafe_release"] if n==5 and phase.endswith("v") and i==0 else []
                ledger.finish(ident,{"official":{"success_1_0x":success},"process":{"progress_units":depth,"max_units":10 if t=="long" else 5,"issues":issues}})
            return ledger.trials(phase)
        initial=state["baseline"]
        batch(db,state,"baseline",state["plan"]["baseline"],initial,episodes,tasks,None)
        with patch("rsi_engine_v2.run_batch",batch):
            def step(task,n):
                _,src=load_bundle(study,state["pool"][task]["version"]);sig="def run(api, skills, task_meta):"
                p=work/f"lineage-{n}.json"
                req={"task":task,"parent_sha256":checksum(src[task].encode()),"hypothesis":"Offline lineage fixture",
                     "expected_stage":"S1","edits":[{"old":sig,"new":sig+"\n    revision_"+str(n)+" = "+str(n)}]}
                atomic(p,encode(req).encode())
                return run_round(db,state,parser().parse_args(base+["round","--patch",str(p)]),episodes,tasks)
            a=step("object",1)
            assert a["decision"]["exploration"]["retained"] and state["champion"]==initial
            b=step("object",2)
            assert not b["decision"]["exploration"]["retained"] and state["pool"]["object"]["version"]==a["bundle"]
            c=step("spatial",3)
            assert state["champion"]==c["bundle"] and state["pool"]["object"]["version"]==a["bundle"]
            d=step("object",4)
            assert d["parent"]["version"]==a["bundle"] and d["official_parent"]==c["bundle"]
            assert state["champion"]==d["bundle"] and state["pool"]["object"]["version"]==d["bundle"]
            assert state["champion_phase_by_task"]["spatial"]=="r03v" and d["official_parent_phase"]=="baseline"
            _,mods=load_bundle(study,d["bundle"])
            assert "revision_1" in mods["object"] and "revision_4" in mods["object"] and "revision_3" in mods["spatial"]
            assert "revision_2" not in mods["object"]
            e=step("object",5)
            assert e["decision"]["official"]["delta"]==1 and not e["decision"]["official"]["promoted"]
            assert not e["decision"]["exploration"]["retained"] and state["champion"]==d["bundle"]
        return "exploration-only improvement, rollback, per-task champion ancestry, cross-task composition, unsafe validation gain rejected"
    finally:db.close()


def mock_campaign(args,work):
    # Use a byte-for-byte snapshot of all V2 modules. Concurrent edits in the checkout cannot alter a running fixture.
    from rsi_engine_v2 import parser, run_cli
    from rsi_store_v2 import Ledger, encode, atomic
    from policy_review_v2 import checksum
    from deepseek_v2 import parser as cloud_parser, run as cloud_run
    study=work/"study"
    prefix=["--repo",str(args.repo),"--v1-tools",str(args.v1_tools),"--study",str(study)]
    def cli(*words):return run_cli(parser().parse_args(prefix+list(words)))
    plan=cli("plan")
    init=cli("init","--backend","mock","--seed-dir",str(HERE))
    assert not init["baseline_provenance"]["model_origin_verified"]
    smoke=cli("--mock-frames","smoke");assert smoke["scored"]==8 and smoke["mock_schedule_rehearsed"] and not smoke["passed"]
    sql=Ledger(study)
    try:
        assert not any(r["result"]["policy_error"] or r["result"]["process"]["provider_errors"] for r in sql.trials("smoke"))
        assert all(r["result"]["process"]["progress_units"]==0 for r in sql.trials("smoke"))
    finally:sql.close()
    assert cli("smoke")["scored"]==8 and cli("status")["reserved_resets"]==8
    if not args.full:return {"smoke":8,"physical_gate_passed":False}
    assert cli("baseline")["scored"]==100
    common=["--v1-tools",str(args.v1_tools)]
    s=cloud_run(cloud_parser().parse_args(common+["--out",str(work/"seed-prepared"),"seed","--repo",str(args.repo)]))
    assert s["mode"]=="prepared_only"
    # Captured-response shape only, never send or load a secret.
    seedreply={"modules":{t:(HERE/("task_"+t+".py")).read_text() for t in plan["probe"]}}
    def reply(data,path):
        atomic(path,encode({"id":"offline","model":"offline-fixture","choices":[{"finish_reason":"stop","message":{"content":json.dumps(data)}}]}).encode())
    replay=work/"replay";replay.mkdir()
    seedfile=replay/"seed.json";reply(seedreply,seedfile)
    s=cloud_run(cloud_parser().parse_args(common+["--out",str(work/"offline-seed"),"--replay-response",str(seedfile),"seed","--repo",str(args.repo)]))
    assert s["dry_run"] is True and set(s["module_sha256"])==set(plan["probe"])
    for n in range(1,11):
        task=cli("select")["task"];packet=work/("feedback-"+str(n))
        fb=cli("feedback","--task",task,"--out",str(packet))
        assert fb["actually_scored_cases"]==8
        source=(packet/fb["source_file"]).read_text()
        old="def run(api, skills, task_meta):"
        req={"task":task,"parent_sha256":checksum(source.encode()),"hypothesis":"Offline bookkeeping fixture, behavior deliberately unchanged",
             "expected_stage":"S1","edits":[{"old":old,"new":old+"\n    fixture_revision = "+str(n)}]}
        res=work/("cloud-"+str(n));raw=replay/f"round-{n:02d}.json";reply(req,raw)
        receipt=cloud_run(cloud_parser().parse_args(common+["--out",str(res),"--replay-response",str(raw),"patch","--feedback",str(packet/"feedback.json")]))
        assert receipt["dry_run"] and receipt["patch_sha256"]==checksum((res/"patch.json").read_bytes())
        result=cli("round","--patch",str(res/"patch.json"))
        assert not result["decision"]["official"]["promoted"] and not result["decision"]["exploration"]["retained"]
        if n==1:
            assert cli("round","--patch",str(res/"patch.json"))==result
            assert cli("status")["reserved_resets"]==132
    cli("freeze");final=cli("final")
    assert final["completed"]==100 and final["reserved"]==448
    assert cli("final")==final and cli("status")["champion"]==init["baseline"]
    import campaign_v2
    auto=campaign_v2.parser().parse_args(["--repo",str(args.repo),"--study",str(work/"automatic"),"--backend","mock",
                                         "--v1-tools",str(args.v1_tools),"--replay-dir",str(replay)])
    auto_result=campaign_v2.run(auto)
    assert auto_result==final and campaign_v2.run(auto)==final
    return {"smoke":8,"baseline":100,"rounds":10,"probe_per_round":8,"same_task_validation_per_round":16,"final":100,"reservations":448,
            "mock_complete":True,"automatic_campaign_replay":"independently completed 448 and resumed without another reset",
            "physical_gate_passed":False,"updates_applied_to_network_weights":0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--v1-tools",type=Path,default=HERE.parent/"agent_rsi")
    p.add_argument("--temp-parent",type=Path,default=Path.cwd())
    p.add_argument("--full",action="store_true")
    p.add_argument("--unit-only",action="store_true")
    a=p.parse_args();a.repo=a.repo.resolve();a.v1_tools=a.v1_tools.resolve()
    if a.temp_parent.resolve().is_relative_to(a.repo) or any(x.lower()=="course_resource" for x in a.temp_parent.parts):
        raise ValueError("Temporary QA output must be outside course_resource")
    with tempfile.TemporaryDirectory(prefix="air5023-v2-check-",dir=a.temp_parent) as tmp:
        work=Path(tmp)
        if not a.unit_only:
            snap=work/"source"/"agent_rsi_v2";snap.mkdir(parents=True)
            for module in HERE.glob("*.py"):shutil.copy2(module,snap/module.name)
            shutil.copytree(HERE/"providers",snap/"providers",ignore=shutil.ignore_patterns("__pycache__"))
            sys.path.insert(0,str(snap))
            global_module=globals()
            global_module["HERE"]=snap
        checks=unit(a,work)
        print(json.dumps({"unit_checks":checks},ensure_ascii=False),flush=True)
        if not a.unit_only:
            print(json.dumps({"fault_recovery":fault_recovery(a,work)},ensure_ascii=False),flush=True)
            print(json.dumps({"lineage":lineage(a,work)},ensure_ascii=False),flush=True)
            print(json.dumps(mock_campaign(a,work),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
