"""Run the 448-reset development comparison against the group's pinned public LIBERO harness."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode=True
from evidence_v2 import EndObserver, PublicPolicy, Recorder
from feedback_v2 import export_feedback
from policy_review_v2 import TASKS, apply_edit, checksum, load_task
from process_eval import ProcessObserver, TARGETS
from preflight_lock import BACKEND, canonical, check_manifest, validate_preflight
from rsi_store_v2 import (Ledger, MAX_RESETS, PROTOCOL, atomic, compare_official_task, compare_process,
                          encode, freeze_bundle, immutable, load_bundle, now, preregister, select_next_task)

HERE=Path(__file__).resolve().parent
MODEL_VERSION="DeepSeek-V4.1-Flash"
MODEL_ID="deepseek-flash"
V1_HISTORY={"selection_rounds":10,"dev_resets":265,"frozen_policy_sha256":"62a8ffeca17d85680fc2d297390a6b50d6a8c20b3e91f7e84ce71a2697ee9c21",
            "source":"2026-11-30-training/records/freeze-receipt.json and real rollout ledger"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def asset_hash(p):
    return checksum(Path(p).read_bytes())


def focus_order(value):
    if value=="adaptive":return None
    order=[t.strip() for t in value.split(",")]
    if not order or any(t not in TASKS for t in order):raise ValueError("Unknown task in --focus-order")
    return order


def protect(path,repo):
    p=Path(path).absolute()
    if any(s.casefold()=="course_resource" for s in p.parts) or p.resolve().is_relative_to(repo) or repo.is_relative_to(p.resolve()):
        raise ValueError("Study output must be separate from course_resource and the benchmark repository")
    return p.resolve()


def load_legacy(directory):
    sys.path.insert(0,str(directory))
    try:
        import dev_runner
        return dev_runner
    finally:
        sys.path.pop(0)


def source_lock(repo):
    # Task code is snapshotted separately. Trial evidence and tests are outputs.
    files=list(HERE.glob("*.py"))+list((HERE/"providers").rglob("*.py"))
    project={str(p.relative_to(HERE)).replace("\\","/"):checksum(p.read_text(encoding="utf-8-sig").encode())
        for p in sorted(files)
        if not p.name.startswith(("gate_a_","verify_","test_","task_")) and "__pycache__" not in p.parts}
    group={p.name:checksum(p.read_text(encoding="utf-8").encode()) for p in sorted((repo/"harness").glob("*.py"))}
    return {"v2":project,"harness":group}


def real_runtime(runtime_path, preflight_path):
    if not runtime_path or not preflight_path:
        raise ValueError("Actual simulation requires --runtime-lock and the automatic --gpu-preflight receipt")
    runtime = read_json(runtime_path)
    validate_preflight(read_json(preflight_path), runtime)
    return runtime


class PinnedVision:
    """Bind each real observation to the SAM 3.1 stack used for the GPU preflight."""
    def __init__(self,client,fingerprint):
        self.client=client
        self.fingerprint=fingerprint

    def verify(self,archive=None):
        health=self.client.health()
        if (health.get("status")!="ready" or health.get("backend")!=BACKEND or health.get("attestation")!="content-locked"
                or health.get("provider_fingerprint")!=self.fingerprint):
            raise ValueError("The live SAM 3.1 provider does not match the frozen stack")
        manifest=self.client.provider_lock()
        check_manifest(manifest.get("lock",{}))
        raw=canonical(manifest["lock"])
        if manifest.get("provider_fingerprint")!=self.fingerprint or "sha256:"+checksum(raw)!=self.fingerprint:
            raise ValueError("The vision service's artifact manifest does not match its fingerprint")
        if archive is not None:
            immutable(archive,raw)
        return manifest["lock"]

    def reset(self):
        return self.client.reset()

    def analyze(self,*args,**kwargs):
        result=self.client.analyze(*args,**kwargs)
        if result.get("provider_fingerprint")!=self.fingerprint:
            raise RuntimeError("Vision provider changed during a scored rollout")
        return result


class GpuSampler:
    def __init__(self,enabled):
        self.enabled=enabled;self.samples=[];self.done=threading.Event();self.thread=None

    def get(self):
        try:
            csv=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.total,memory.used",
                       "--format=csv,noheader,nounits"],text=True,timeout=4,stderr=subprocess.DEVNULL)
            total,used=(int(x.strip()) for x in csv.strip().splitlines()[0].split(","))
            self.samples.append((total,used))
        except (OSError,ValueError,IndexError,subprocess.SubprocessError):pass

    def start(self):
        if not self.enabled:return
        self.get()
        if not self.samples:raise RuntimeError("GPU memory telemetry is unavailable before the real smoke trial")
        def loop():
            while not self.done.wait(0.8):self.get()
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread:self.thread.join(4.5)
        if not self.samples:return {}
        return {"samples":len(self.samples),"total_mib":min(v[0] for v in self.samples),"peak_used_mib":max(v[1] for v in self.samples)}


class EmptyVision:
    def reset(self):pass
    def analyze(self,obs,queries,*,view="agentview"):
        return {"instances":[],"labels":{q:{"id":None,"evidence":None} for q in queries},
                "view":view,"provider":"mock-empty","available":True}
    def close(self):pass


class EmptyGrasps:
    def __getattr__(self,name):
        if name.startswith("_"):raise AttributeError(name)
        raise RuntimeError("No grasp model on the empty-camera benchmark mock")


def live_stack(runtime, archive):
    from providers.vision import VisionClient
    from providers.grasp import GraspClient
    sensor = PinnedVision(VisionClient(port=int(runtime.get("vision_port",18772))), runtime["provider_fingerprint"])
    sensor.verify(archive)
    lock = runtime["grasp"]
    grasps = GraspClient(port=lock["port"])
    grasps.verify_stack(lock["metadata"]["gripper_config"], lock["files"], previous=lock)
    return sensor, grasps


def combined_usage(state, resets):
    real=state["env"]["backend"]=="libero"
    rounds=len(state["rounds"]) if real else 0
    return {"v1_real_rounds":10,"v1_real_resets":265,"v2_real_rounds":rounds,
            "v2_real_reset_reservations":resets if real else 0,"combined_real_rounds":10+rounds,
            "combined_real_reset_reservations":265+(resets if real else 0),"course_round_limit":10,
            "scope":"development; a changed stack does not itself grant additional official rounds"}


def settings(args,repo,legacy):
    backend=args.backend
    if backend=="libero":
        runtime=real_runtime(args.runtime_lock,args.gpu_preflight)
    else:
        runtime=read_json(args.runtime_lock) if args.runtime_lock else {}
    return {"backend":backend,"simulator_perception":"rgbd_projection","control":"macro_target_eef",
         "api_model":MODEL_ID,"model_version":MODEL_VERSION,"dev_sha256":legacy.DEV_SHA,
         "manifest_sha256":legacy.MANIFEST_SHA,"frozen_sources":source_lock(repo),"dev_reader_sha256":asset_hash(legacy.__file__),
         "gpu_preflight_sha256":asset_hash(args.gpu_preflight) if args.gpu_preflight else None,"runtime_lock":runtime}


def bootstrap(ledger,args,repo,protocol,legacy):
    if ledger.get_state():raise ValueError("Study is already initialized")
    env=settings(args,repo,legacy)
    focus=focus_order(args.focus_order)
    if env["backend"]=="libero" and not args.seed_receipt:
        raise ValueError("Real Agent and Agent+RSI must share the same model-generated zero-demo v0 receipt; run deepseek_v2.py seed")
    if env["backend"]=="libero":
        live_stack(env["runtime_lock"],ledger.dir/"locks"/"live-provider.json")
    seed_dir=(args.seed_dir or HERE).resolve()
    modules={t:(seed_dir/("task_"+t+".py")).read_bytes() for t in TASKS}
    bundle=freeze_bundle(ledger.dir,modules);hashes,_=load_bundle(ledger.dir,bundle)
    provenance={"kind":"shared_reference_modules","model_origin_verified":False}
    if args.seed_receipt:
        receipt=read_json(args.seed_receipt)
        if (receipt.get("schema")!="air5023-v2-model-receipt" or receipt.get("purpose")!="seed"
                or receipt.get("requested_model")!=MODEL_ID or receipt.get("module_sha256")!=hashes
                or not receipt.get("returned_model") or receipt.get("finish_reason")!="stop" or receipt.get("dry_run") is not False
                or receipt.get("generation_status")!="accepted" or receipt.get("identity_verified") is not True):
            raise ValueError("Seed receipt does not certify these four exact modules")
        from deepseek_v2 import same_model_identity
        if not receipt.get("model_identity") or not same_model_identity(receipt,receipt):
            raise ValueError("Missing DeepSeek catalog identity for the shared v0")
        provenance={"kind":"model_generated_shared_v0","model_origin_verified":True,
                    "receipt_sha256":asset_hash(args.seed_receipt),"returned_model":receipt.get("returned_model"),
                    "model_identity":receipt["model_identity"]}
        immutable(ledger.dir/"receipts"/"v0.json",args.seed_receipt.read_bytes())
    if args.gpu_preflight:immutable(ledger.dir/"locks"/"gpu-preflight.json",args.gpu_preflight.read_bytes())
    if args.runtime_lock:immutable(ledger.dir/"locks"/"runtime.json",args.runtime_lock.read_bytes())
    state={"schema":"air5023-rsi-448-v2","created":now(),"env":env,"plan":preregister(protocol),"baseline":bundle,
           "baseline_provenance":provenance,"champion":bundle,"rounds":[],"focus":focus,
           "champion_phase_by_task":{t:"baseline" for t in TASKS},"champion_probe_by_task":{t:"baseline" for t in TASKS},
           "pool":{t:{"version":bundle,"phase":"baseline","validation_phase":"baseline"} for t in TASKS},"gate_b":None,"frozen":None,
           "scope":"engineering rerun after V1, not an unseen test or a fresh official course budget",
           "history":{"prior_v1":V1_HISTORY,"v2_reset_cap":MAX_RESETS,"combined_possible_real_dev_resets":265+MAX_RESETS,
                      "team_dev_reset_limit":2000,"team_iteration_limit":10,"new_course_rounds_granted":False,
                      "formal_test_episodes_run":0},
           "circuit":{"blocked":False,"key":None,"consecutive":0,"resumptions":[]}}
    ledger.save_state(state)
    return state


def update_circuit(state,errors):
    circuit=state["circuit"]
    # Count consecutive independent rollouts with the same service failure.
    unique=sorted(set(errors))
    if not unique:
        circuit.update(key=None,consecutive=0);return
    key=circuit["key"] if circuit["key"] in unique else unique[0]
    count=circuit["consecutive"]+1 if circuit["key"]==key else 1
    circuit.update(key=key,consecutive=count,blocked=(count>=2))


def study_status(ledger):
    ledger.db.execute("BEGIN")
    state=ledger.get_state()
    if not state:raise ValueError("Campaign initialization did not finish")
    paths=[ledger.dir/"receipts"/"v0.json"] if state["baseline_provenance"]["model_origin_verified"] else []
    paths += [ledger.dir/"patches"/f"{r['number']:02d}"/"model-receipt.json" for r in state["rounds"] if r.get("model_receipt")]
    proposals=ledger.dir/"proposals"
    paths+=list(proposals.glob("*/send-*/completion.json"))
    credits={"calls":0,"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"unreported_usage":0,
             "sent_attempts_without_recorded_response":sum(not p.with_name("completion.json").is_file() for p in proposals.glob("*/send-*/dispatch.json")),
             "prepared_without_dispatch":sum(not p.with_name("dispatch.json").is_file() and not p.with_name("completion.json").is_file()
                                              for p in proposals.glob("*/send-*/request.json"))}
    seen=set()
    for p in paths:
        rec=read_json(p)
        if rec.get("dry_run") is not False:continue
        tag=rec.get("request_id") or (rec.get("request_sha256"),rec.get("completed"),rec.get("answer_sha256"))
        if tag in seen:continue
        seen.add(tag);credits["calls"]+=1
        usage=rec.get("usage")
        if not isinstance(usage,dict):
            credits["unreported_usage"]+=1;continue
        for k in ("prompt_tokens","completion_tokens","total_tokens"):
            credits[k]+=int(usage.get(k,0))
    return {"reserved_resets":ledger.count(),"max_resets":MAX_RESETS,"backend":state["env"]["backend"],
            "combined_usage":combined_usage(state,ledger.count()),
            "baseline":state["baseline"],"baseline_provenance":state["baseline_provenance"],"champion":state["champion"],
            "pool":state["pool"],"champion_phase_by_task":state.get("champion_phase_by_task"),
            "design":state["plan"].get("design","legacy-cross-task"),"history":state.get("history"),
            "gate_b":state["gate_b"],"rounds":state["rounds"],"frozen":state["frozen"],
            "phase_attempts":[dict(r) for r in ledger.db.execute("SELECT phase,status,count(*) AS attempts FROM trials GROUP BY phase,status ORDER BY min(id)")],
            "circuit":state["circuit"],"offline_code_generation_recorded_usage":credits}


def gate_b(rows,backend):
    scored=[r for r in rows if r["status"]=="scored"]
    done=len(scored)==8 and all(sum(r["task"]==t for r in scored)==2 for t in TASKS)
    def complete_some(task,minimum):
        return any(r["task"]==task and all(r["result"]["process"]["prefix_by_target"].get(q,0)>=minimum for q in TARGETS[task]) for r in scored)
    critical={t:complete_some(t,3) for t in TASKS}
    critical["verified_placement"]=any(complete_some(t,5) for t in ("object","spatial"))
    critical["sustained_drawer_motion"]=complete_some("goal",4)
    unsafe=[r["id"] for r in scored if r["result"]["process"]["issues"]]
    errors=[r["id"] for r in scored if r["result"].get("policy_error") or r["result"]["process"].get("provider_errors")]
    timings=sorted(r["result"]["wall_sec"] for r in scored)
    wall=sum(timings)/len(timings) if timings else None
    stats=[r["result"].get("gpu",{}) for r in scored]
    memory_ok=done and all(s and s["samples"]>0 and s["peak_used_mib"]<s["total_mib"] for s in stats)
    passed=bool(backend=="libero" and done and all(critical.values()) and not unsafe and not errors and memory_ok and wall<=20*3600/MAX_RESETS)
    projections=None
    if done and backend=="libero":
        seconds={t:sum(r["result"]["wall_sec"] for r in scored if r["task"]==t)/2 for t in TASKS}
        fixed=sum(timings)+50*sum(seconds.values())
        projections={"mean_seconds_per_task":seconds,"fixed_208_hours":fixed/3600,
                     "fastest_task_240_plus_fixed_hours":(fixed+240*min(seconds.values()))/3600,
                     "slowest_task_240_plus_fixed_hours":(fixed+240*max(seconds.values()))/3600,
                     "basis":"two measured episodes per task; simulator time only, no generation, builds or retries"}
    return {"schema":"air5023-gate-b-v2","passed":passed,"backend":backend,"mock_schedule_rehearsed":done and backend=="mock",
        "scored":len(scored),"critical_motion_by_task":critical,"unsafe_trials":unsafe,"error_trials":errors,
        "mean_seconds":wall,"slowest_seconds":max(timings) if timings else None,"projected_448_hours":(wall*MAX_RESETS/3600 if timings else None),
        "max_mean_seconds":20*3600/MAX_RESETS,"task_mix_projection":projections,"whole_gpu_observed":bool(memory_ok),"trial_memory":stats}


def shared_v0_smoke(rows,backend):
    """Record all capability outcomes; a one-shot baseline is never selected on success."""
    report=gate_b(rows,backend)
    scored=[r for r in rows if r["status"]=="scored"]
    from preflight_lock import STARTS
    macro_ok=True
    identity_ok=(len(rows)==8 and len(scored)==8
                 and all({r.get("eid") for r in scored if r["task"]==t}==set(ids) for t,ids in STARTS.items())
                 and len({r.get("bundle") for r in scored})==1 and all(r.get("bundle") for r in scored))
    for row in scored:
        native=row["result"].get("official",{})
        identity_ok=identity_ok and row.get("phase")=="smoke" and native.get("episode_id")==row.get("eid") and native.get("split")=="dev" and native.get("task_key")==row["task"]+"_t0"
        macro=native.get("macro_turns")
        macro_ok=macro_ok and type(macro) is int and 0<=macro<=(25 if row["task"]=="long" else 15)
        macro_ok=macro_ok and all(type(native.get(k)) is bool for k in ("success_1_0x","success_1_5x"))
    complete=len(scored)==8 and all(sum(r["task"]==t for r in scored)==2 for t in TASKS)
    report["engineering_reference_criteria_if_applied_to_v0"]=report["passed"]
    report["valid_native_counts_and_outcomes"]=bool(macro_ok and complete and identity_ok)
    report["matched_frozen_starts_and_bundle"]=bool(identity_ok)
    report["passed"]=bool(backend=="libero" and complete and macro_ok and identity_ok and report["whole_gpu_observed"]
                          and not report["error_trials"] and not report["unsafe_trials"])
    report["scope"]="once-generated shared v0 engineering integrity; capability scored without selection"
    return report


def run_batch(ledger,state,phase,ids,bundle,episodes,tasks,args):
    from harness.budget_tracker import CostLedger
    from harness.env_adapter import create_env_adapter,rollout_episode
    from importlib import import_module
    if str(HERE.parent) not in sys.path:sys.path.insert(0,str(HERE.parent))
    Policy=import_module(HERE.name+".policy_v2").Policy
    if state["circuit"]["blocked"]:raise ValueError("Repeated provider failure: inspect the circuit in status before resuming")
    if state.get("schema")=="air5023-v3":
        from evolution_v3 import bind,load_bindings
        from round_gate_v3 import reset_allowed
        reset_allowed(ledger.dir,state,phase)
        hashes,code=load_bindings(ledger.dir,bundle)
        functions={t:bind(src) for t,src in code.items()}
    else:
        hashes,code=load_bundle(ledger.dir,bundle)
        functions={t:load_task(src) for t,src in code.items()}
    seen={r["slot"]:r for r in ledger.trials(phase)}
    pending=[(i,eid) for i,eid in enumerate(ids) if i not in seen or (args.retry_incomplete and seen[i]["status"]!="scored")]
    if not pending:return ledger.trials(phase)
    final_reserve=0 if phase=="final" else 100
    if len(pending)+ledger.count()+final_reserve>MAX_RESETS:
        raise ValueError("This batch exceeds remaining resets after reserving the 100 final trials; freeze earlier or inspect interrupted attempts")
    backend=state["env"]["backend"]
    sensor=grasps=None
    if backend=="libero":
        sensor,grasps=live_stack(state["env"]["runtime_lock"],ledger.dir/"locks"/"live-provider.json")
    env=create_env_adapter(backend,perception_mode="rgbd_projection",control_mode="macro_target_eef")
    try:
        for slot,eid in pending:
            ep=episodes[eid];task=ep["task_key"].removesuffix("_t0")
            if state.get("schema")=="air5023-v3":
                reset_allowed(ledger.dir,state,phase)
                if grasps is not None:grasps.start_episode(eid)
            sampler=GpuSampler(backend=="libero" and (phase=="smoke" or state.get("schema")=="air5023-v3"))
            sampler.start()
            try:
                ident=ledger.reserve(phase,slot,ep,task,hashes[task],bundle,args.retry_incomplete)
            except BaseException:
                sampler.stop();raise
            if ident is None:
                sampler.stop();continue
            folder=ledger.dir/"trials"/str(ident) if (backend=="libero" or args.mock_frames) else None
            rec=Recorder(folder);proc=ProcessObserver(task,rec.save_event);cost=CostLedger()
            def observe(event):
                proc(event)
                rec.observe_process(proc)
            params={"task_modules":functions,"observer":observe}
            if backend=="mock":params.update(vision=EmptyVision(),grasps=EmptyGrasps())
            else:params.update(vision=sensor,grasps=grasps)
            policy=None;error=None;result={};t0=time.monotonic()
            try:
                policy=PublicPolicy(Policy(**params),rec)
                measured=rollout_episode(EndObserver(env,rec),policy,ep,tasks[ep["task_key"]],ledger=cost)
                result["official"]=measured.to_dict()
                result["policy_error"]=policy.policy.last_episode_error
                if proc.provider_errors:
                    error="Provider failure during rollout: "+", ".join(sorted(set(proc.provider_errors)))
            except Exception as exc:
                error=f"{type(exc).__name__}: {exc}"
            finally:
                if policy:
                    try:policy.close()
                    except Exception as exc:
                        error=error or f"Policy close: {type(exc).__name__}: {exc}"
                try:
                    frames=rec.finish(official_success=(result.get("official") or {}).get("success_1_0x"))
                    result["frame_selection"]=rec.selection
                except Exception as exc:
                    frames={}
                    error=error or f"Evidence persistence: {type(exc).__name__}: {exc}"
                result.update(instruction=tasks[ep["task_key"]]["instruction"],wall_sec=round(time.monotonic()-t0,4),
                              process=proc.result(end_step=rec.last_public_step),gpu=sampler.stop(),frames=frames)
                cost.eval_wall_sec=result["wall_sec"]
                if backend=="libero":cost.gpu_hours=result["wall_sec"]/3600
                result["cost"]=cost.to_dict()
                from physical_milestones import terminal_censoring
                result["terminal_censoring"]=terminal_censoring(result.get("official",{}),result["process"],rec.events)
                ledger.finish(ident,result,error)
            update_circuit(state,proc.provider_errors)
            ledger.save_state(state)
            if error:raise RuntimeError("Reserved trial failed; see ledger: "+error)
            if state["circuit"]["blocked"]:raise RuntimeError("Circuit paused after two matching provider errors")
    finally:env.close()
    return ledger.trials(phase)


def all_scored(rows,n):
    return len(rows)==n and all(r["status"]=="scored" for r in rows)


def require_smoke(state):
    gate=state.get("gate_b") or {}
    if state["env"]["backend"]=="mock":
        if not gate.get("mock_schedule_rehearsed"):raise ValueError("Finish the eight fixture smoke slots first")
    elif not gate.get("passed"):raise ValueError("Physical Gate B is incomplete or failed; review smoke evidence before RSI")


def create_round(ledger,state,request,path,receipt=None):
    i=len(state["rounds"])+1
    if i>10 or state.get("frozen"):raise ValueError("No further development round is available")
    if state["rounds"] and not state["rounds"][-1].get("decision"):raise ValueError("Complete the preceding candidate")
    task=request.get("task")
    if task not in TASKS:raise ValueError("Unknown target task")
    selection=select_next_task(ledger,state,state.get("focus"))
    if selection["task"]!=task:
        raise ValueError("The patch is not for the task chosen by the frozen scheduler")
    parent=state["pool"][task]
    _,modules=load_bundle(ledger.dir,state["champion"])
    _,parent_modules=load_bundle(ledger.dir,parent["version"])
    module,diff=apply_edit(parent_modules[task],request,task)
    modules[task]=module
    version=freeze_bundle(ledger.dir,modules)
    child_hash=checksum(module.encode())
    initial,_=load_bundle(ledger.dir,state["baseline"])
    repeated=(child_hash==initial[task] or any(r.get("child_sha256")==child_hash for r in state["rounds"] if r["task"]==task))
    folder=ledger.dir/"patches"/f"{i:02d}"
    raw=path.read_bytes()
    if receipt:
        attest=read_json(receipt)
        if (attest.get("schema")!="air5023-v2-model-receipt" or attest.get("purpose")!="patch" or attest.get("requested_model")!=MODEL_ID
                or attest.get("dry_run") is not False or attest.get("finish_reason")!="stop" or attest.get("patch_sha256")!=checksum(raw)
                or attest.get("identity_verified") is not True or attest.get("generation_status")!="accepted"
                or attest.get("parent_sha256")!=request["parent_sha256"] or attest.get("updated_sha256")!=child_hash):
            raise ValueError("Cloud receipt does not match this patch")
        from deepseek_v2 import same_model_identity
        if state["baseline_provenance"].get("model_origin_verified") and not same_model_identity(state["baseline_provenance"],attest):
            raise ValueError("The served DeepSeek revision differs from the shared seed receipt")
        immutable(folder/"model-receipt.json",receipt.read_bytes())
    immutable(folder/"request.json",raw);immutable(folder/"change.diff",diff.encode())
    row={"number":i,"task":task,"parent":parent.copy(),"official_parent":state["champion"],
        "official_parent_phase":state["champion_phase_by_task"][task],"selection":selection,"bundle":version,
        "parent_sha256":request["parent_sha256"],"child_sha256":child_hash,"diff_sha256":checksum(diff.encode()),
        "hypothesis":request["hypothesis"],"diagnosis":request.get("diagnosis"),
        "expected_stage":request["expected_stage"],"patch_sha256":checksum(raw),"model_receipt":bool(receipt)}
    if repeated:
        row.update(kind="duplicate_module",resets=0,decision={"duplicate_module":True},
                   reason="This exact task module has already been evaluated")
    return row


def require_physical_baseline(ledger,state):
    if state["env"]["backend"]!="libero":return
    if ledger.scored_count("baseline")!=100:raise ValueError("A complete shared baseline is required")
    report=ledger.dir/"baseline-physical.json"
    if not report.is_file():raise ValueError("Missing measured baseline summary")
    counts=read_json(report)["totals"]
    if counts["episodes"]!=100 or not (counts["one_physical_subgoal"] or counts["standard"] or counts["extended"]):
        raise ValueError("The shared baseline completed no physical subgoal or official task")


def run_round(ledger,state,args,episodes,tasks):
    require_physical_baseline(ledger,state)
    require_smoke(state)
    if ledger.scored_count("baseline")!=100:raise ValueError("Freeze and score the shared baseline before RSI")
    if state["frozen"]:raise ValueError("Study is frozen")
    request=read_json(args.patch);fingerprint=asset_hash(args.patch)
    if state["rounds"] and state["rounds"][-1]["patch_sha256"]==fingerprint:
        r=state["rounds"][-1]
        if "decision" in r:return r
    else:
        if ledger.count()+24+100>MAX_RESETS:
            raise ValueError("A new 24-reset round would consume the reserved 100 final starts; freeze the existing champion")
        if state["env"]["backend"]=="libero" and not args.model_receipt:
            raise ValueError("Real RSI candidates need a matching deepseek_v2.py receipt")
        r=create_round(ledger,state,request,args.patch,args.model_receipt)
        state["rounds"].append(r);ledger.save_state(state)
        if r.get("decision"):return r
    n=r["number"];task=r["task"];prefix=f"r{n:02d}";ids=state["plan"]["probe"][task]
    probes=run_batch(ledger,state,prefix+"p",ids,r["bundle"],episodes,tasks,args)
    if not all_scored(probes,8):raise ValueError("Probe incomplete; resume missing slots, explicitly retry an interruption, or discard")
    ids_val=state["plan"]["validation"][task]
    validation=run_batch(ledger,state,prefix+"v",ids_val,r["bundle"],episodes,tasks,args)
    if not all_scored(validation,16):raise ValueError("Incomplete same-task validation; cannot promote an unpaired score")
    a=ledger.matched(r["official_parent_phase"],task,ids_val)
    official=compare_official_task(a,validation,ids_val,task)
    old=ledger.matched(r["parent"]["phase"],task,ids)
    if not all_scored(old,8):raise ValueError("Missing parent probe scores for the eight paired starts")
    exploration=compare_process(old,probes,ids)
    parent_val=ledger.matched(r["parent"]["validation_phase"],task,ids_val)
    parent_delta=compare_official_task(parent_val,validation,ids_val,task)["delta"]
    unsafe=any(v["result"]["process"]["issues"] for v in probes+validation)
    official.update(promoted=(official["delta"]>0 and not unsafe),unsafe_observation=unsafe)
    if official["promoted"]:
        state["champion"]=r["bundle"]
        state["champion_phase_by_task"][task]=prefix+"v"
        state["champion_probe_by_task"][task]=prefix+"p"
    eligible=not unsafe and min(official["delta"],parent_delta)>=0
    sync=official["promoted"] and official["delta"]+exploration["standard_success_delta"]>0
    exploration.update(eligible_standard_outcome=eligible,validation_delta_vs_pool=parent_delta,
                       unsafe_observation=unsafe,retained=eligible and (exploration["retained"] or sync))
    if exploration["retained"]:
        state["pool"][task]={"version":r["bundle"],"phase":prefix+"p","validation_phase":prefix+"v"}
    r["decision"]={"official":official,"exploration":exploration}
    ledger.save_state(state)
    return r


def record_rejected(ledger,state,task,path):
    """Charge a returned, invalid patch exactly once, with zero simulated resets."""
    from deepseek_v2 import same_model_identity
    require_smoke(state)
    if state["env"]["backend"]!="libero" or not all((path.is_file(),ledger.scored_count("baseline")==100)):
        raise ValueError("Only real post-baseline model returns can consume a rejected round")
    digest=asset_hash(path)
    if state["rounds"] and state["rounds"][-1].get("rejected_completion_sha256")==digest:return state["rounds"][-1]
    n=len(state["rounds"])+1
    job=ledger.dir/"proposals"/f"round-{n:02d}"
    if (state["frozen"] or n>10 or path.resolve().parent.parent!=job.resolve()
            or path.name!="completion.json" or not path.parent.name.startswith("send-")
            or select_next_task(ledger,state,state.get("focus"))["task"]!=task):
        raise ValueError("The rejected request does not belong to the scheduled round")
    rec=read_json(path)
    if (rec.get("schema")!="air5023-v2-model-receipt" or rec.get("requested_model")!=MODEL_ID or rec.get("purpose")!="patch"
            or rec.get("dry_run") is not False or rec.get("generation_status")!="content_invalid"
            or rec.get("identity_verified") is not True or not same_model_identity(state["baseline_provenance"],rec)):
        raise ValueError("The completion cannot certify a returned, invalid patch of the shared model")
    immutable(ledger.dir/"patches"/f"{n:02d}"/"rejected-completion.json",path.read_bytes())
    row={"number":n,"task":task,"kind":"invalid_model_output","parent":state["pool"][task].copy(),
         "patch_sha256":None,"rejected_completion_sha256":digest,"resets":0,
         "reason":str(rec.get("validation_error") or rec.get("finish_reason") or "invalid model output")[:400],
         "decision":{"rejected_generation":True}}
    state["rounds"].append(row)
    ledger.save_state(state)
    return row


def run_cli(args):
    repo=args.repo.resolve();study=protect(args.study,repo);sys.path.insert(0,str(repo))
    if (study/"v3-study.json").exists():
        raise ValueError("Use the V3 one-round entry point with reviewer attestation")
    legacy=load_legacy((args.v1_tools or HERE.parent/"agent_rsi").resolve())
    tasks,dev=legacy.read_protocol(repo);episodes={e["episode_id"]:e for e in dev}
    if args.action=="plan":return preregister(dev)
    if args.action!="init" and not (study/"campaign.sqlite").exists():raise ValueError("Initialize the development study first")
    if args.action=="status":
        # SQLite can serve this snapshot while the simulation process holds the writer lock.
        with closing(Ledger(study,readonly=True)) as journal:return study_status(journal)
    with legacy.writer(study):
        ledger=Ledger(study)
        try:
            if args.action=="init":return bootstrap(ledger,args,repo,dev,legacy)
            state=ledger.get_state()
            if not state:raise ValueError("Campaign initialization did not finish")
            if state["plan"].get("design")!=PROTOCOL:
                raise ValueError("Historical study uses a different frozen design; its results remain readable via status")
            if args.action in ("smoke","baseline","round","final") and (source_lock(repo)!=state["env"]["frozen_sources"] or asset_hash(legacy.__file__)!=state["env"]["dev_reader_sha256"]):
                raise ValueError("Frozen harness or shared V2 tools changed; use a separate study")
            if args.action=="reset-circuit":
                if not state["circuit"]["blocked"]:raise ValueError("Circuit is not blocked")
                if not args.reason.strip():raise ValueError("Record the verified recovery")
                state["circuit"]["resumptions"].append({"at":now(),"reason":args.reason})
                state["circuit"].update(blocked=False,key=None,consecutive=0)
                ledger.save_state(state);return state["circuit"]
            if args.action=="smoke":
                rows=run_batch(ledger,state,"smoke",state["plan"]["smoke"],state["baseline"],episodes,tasks,args)
                state["gate_b"]=shared_v0_smoke(rows,state["env"]["backend"]);ledger.save_state(state)
                atomic(study/"gate-b.json",(encode(state["gate_b"])+"\n").encode());return state["gate_b"]
            if args.action=="baseline":
                require_smoke(state)
                rows=run_batch(ledger,state,"baseline",state["plan"]["baseline"],state["baseline"],episodes,tasks,args)
                from physical_milestones import summarize_physical
                summary=summarize_physical(rows)
                atomic(study/"baseline-physical.json",(encode(summary)+"\n").encode())
                return {"scored":sum(r["status"]=="scored" for r in rows),"frozen_baseline":state["baseline"],"physical":summary}
            if args.action=="round":return run_round(ledger,state,args,episodes,tasks)
            if args.action=="record-rejected":return record_rejected(ledger,state,args.task,args.completion)
            if args.action=="select":
                require_smoke(state)
                require_physical_baseline(ledger,state)
                return select_next_task(ledger,state,state.get("focus"))
            if args.action=="discard":
                if not state["rounds"] or state["rounds"][-1].get("decision") or not args.reason.strip():raise ValueError("Only an unfinished candidate can be discarded with a reason")
                state["rounds"][-1]["decision"]={"discarded":True,"reason":args.reason}
                ledger.save_state(state);return state["rounds"][-1]
            if args.action=="feedback":
                require_smoke(state)
                if ledger.scored_count("baseline")!=100:raise ValueError("Baseline incomplete")
                task=args.task;parent=state["pool"][task];hashes,mods=load_bundle(study,parent["version"])
                ids=state["plan"]["probe"][task]
                rows=[dict(r,source_role="development_probe") for r in ledger.matched(parent["phase"],task,ids)]
                if len(rows)!=len(ids):raise ValueError("Feedback requires all eight scored parent probe starts")
                history=[]
                for past in [r for r in state["rounds"] if r["task"]==task]:
                    if past.get("kind")=="invalid_model_output":
                        history.append({"round":past["number"],"task":task,"kind":"invalid_model_output",
                                        "reason":past["reason"],"decision":{"rejected_generation":True},"resets":0})
                        continue
                    change=(study/"patches"/f"{past['number']:02d}"/"change.diff").read_bytes()
                    if checksum(change)!=past["diff_sha256"]:raise ValueError("Frozen patch history changed")
                    decision=past.get("decision") or {}
                    history.append({"round":past["number"],"task":task,"hypothesis":past["hypothesis"],"diagnosis":past.get("diagnosis"),
                         "expected_stage":past["expected_stage"],"parent_bundle":past["parent"]["version"],
                         "bundle":past["bundle"],"change_diff":change.decode(),"diff_sha256":past["diff_sha256"],
                         "parent_sha256":past["parent_sha256"],"child_sha256":past["child_sha256"],"patch_sha256":past["patch_sha256"],
                         "decision":{"official":{"promoted":decision.get("official",{}).get("promoted",False)},
                                     "exploration":{"retained":decision.get("exploration",{}).get("retained",False)}}})
                    probe_phase=f"r{past['number']:02d}p"
                    observed=ledger.matched(probe_phase,task,ids)
                    if observed:
                        history[-1]["observed_probe"]=[{"case":i,"source_role":"development_probe","process":r["result"]["process"],
                             "standard_success":r["result"]["official"]["success_1_0x"]}
                             for i,r in enumerate(observed)]
                return export_feedback(study,protect(args.out,repo),task=task,parent=parent["version"],parent_sha=hashes[task],
                    source=mods[task],rows=rows,baseline=parent["phase"]=="baseline",history=history)
            if args.action=="freeze":
                require_smoke(state)
                if ledger.scored_count("baseline")!=100 or any("decision" not in r for r in state["rounds"]):
                    raise ValueError("Finish or explicitly discard outstanding development work before freeze")
                state["frozen"]=state["champion"];ledger.save_state(state);return {"frozen":state["frozen"]}
            if args.action=="final":
                if not state["frozen"]:raise ValueError("Freeze the official champion first")
                rows=run_batch(ledger,state,"final",state["plan"]["final"],state["frozen"],episodes,tasks,args)
                scored=[r for r in rows if r["status"]=="scored"]
                from physical_milestones import summarize_physical
                baseline_rows=ledger.trials("baseline")
                initial={r["eid"]:r["result"]["official"]["success_1_0x"] for r in baseline_rows if r["status"]=="scored"}
                initial_extended={r["eid"]:r["result"]["official"]["success_1_5x"] for r in baseline_rows if r["status"]=="scored"}
                physical={"agent":summarize_physical(baseline_rows),"rsi":summarize_physical(scored)}
                atomic(study/"final-physical.json",(encode(physical)+"\n").encode())
                by_task={}
                for t in TASKS:
                    cases=[r for r in scored if r["task"]==t]
                    after={r["eid"]:r["result"]["official"]["success_1_0x"] for r in cases}
                    extended={r["eid"]:r["result"]["official"]["success_1_5x"] for r in cases}
                    by_task[t]={"scored":len(cases),"scheduled":25,"standard_successes":sum(after.values()),
                        "extended_successes":sum(extended.values()),"baseline_extended_same_starts":sum(initial_extended[e] for e in extended),
                        "extended_gained":sum(ok and not initial_extended[e] for e,ok in extended.items()),
                        "extended_lost":sum(initial_extended[e] and not ok for e,ok in extended.items()),
                        "baseline_standard_same_starts":sum(int(initial[e]) for e in after),
                        "gained_starts":sum(bool(ok and not initial[e]) for e,ok in after.items()),
                        "lost_starts":sum(bool(initial[e] and not ok) for e,ok in after.items())}
                return {"frozen":state["frozen"],"split":"dev-retest","completed":len(scored),"reserved":ledger.count(),
                    "combined_usage":combined_usage(state,ledger.count()),
                    "complete":len(scored)==100,"by_task":by_task,"physical":physical,
                    "standard_successes":sum(int(r["result"]["official"]["success_1_0x"]) for r in scored),
                    "extended_successes":sum(int(r["result"]["official"]["success_1_5x"]) for r in scored)}
        finally:ledger.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--study",type=Path,required=True)
    p.add_argument("--v1-tools",type=Path,help="read-only V1 dev reader/lock helpers if not adjacent")
    p.add_argument("--retry-incomplete",action="store_true",help="reserve another reset for a crashed/failed slot; total cap remains 448")
    p.add_argument("--mock-frames",action="store_true",help="record public frames in a small mock rehearsal")
    commands=p.add_subparsers(dest="action",required=True)
    for name in ("plan","smoke","baseline","status","select","freeze","final"):commands.add_parser(name)
    init=commands.add_parser("init");init.add_argument("--backend",choices=("mock","libero"),required=True)
    init.add_argument("--seed-dir",type=Path);init.add_argument("--seed-receipt",type=Path)
    init.add_argument("--focus-order",default="adaptive",help="Preregister adaptive selection or a repeating comma-separated task order")
    init.add_argument("--gpu-preflight",type=Path);init.add_argument("--runtime-lock",type=Path)
    rnd=commands.add_parser("round");rnd.add_argument("--patch",type=Path,required=True);rnd.add_argument("--model-receipt",type=Path)
    rejected=commands.add_parser("record-rejected");rejected.add_argument("--task",choices=TASKS,required=True)
    rejected.add_argument("--completion",type=Path,required=True)
    feedback=commands.add_parser("feedback");feedback.add_argument("--task",choices=TASKS,required=True);feedback.add_argument("--out",type=Path,required=True)
    for name in ("reset-circuit","discard"):commands.add_parser(name).add_argument("--reason",required=True)
    return p

if __name__=="__main__":
    print(json.dumps(run_cli(parser().parse_args()),ensure_ascii=False,indent=2))

