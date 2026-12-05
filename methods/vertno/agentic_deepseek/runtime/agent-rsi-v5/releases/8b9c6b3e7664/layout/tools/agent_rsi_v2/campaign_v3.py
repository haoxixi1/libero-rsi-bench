"""Development experiment with one proposal per invocation and an independent review between rounds."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import secrets
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

from cloud_v3 import dispatch
from deepseek_v2 import parse_object, seed_input, seed_sources, same_model_identity
from evolution_v3 import EMPTY_HELPER, TASKS, candidate, canonical, choose_task, compare, load_bindings, normalize, save_bindings, sha
from feedback_v2 import export_feedback
from feedback_v3 import NEW_API, compact, short_call, short_failure
from physical_milestones import summarize_physical
from round_gate_v3 import next_allowed, verify_review
from rsi_engine_v2 import load_legacy, run_batch, shared_v0_smoke, source_lock
from rsi_store_v2 import immutable, Ledger, preregister


def read(path):
    return json.loads(path.read_bytes())


def save(path,record):
    immutable(path,canonical(record).encode())


def validate_release(args):
    manifest=(args.release/"manifest.json").read_bytes()
    for name,digest in json.loads(manifest).items():
        if sha((HERE/name).read_bytes())!=digest:raise ValueError("Source fingerprint changed: "+name)
    key=sha(manifest)
    verified=read(args.release/"dual-regression.json")
    if not verified["passed"] or verified["release_sha"]!=key:raise ValueError("Dual regression has not been completed")
    for batch in (1,2):
        summary=args.workspace/"engineering"/f"batch-{batch}"/"summary.json"
        if summary.is_file():
            rec=read(summary)
            if rec["passed"] and rec["release_sha"]==key:return key
    from qualification_v3 import supplementary_pass
    if supplementary_pass(args.workspace,key):return key
    from option_a_qualification import passed as option_a_passed
    if option_a_passed(args.workspace,key):return key
    raise ValueError("No successful paired engineering qualification for this release")


def select_rows(ledger,state,task,ref,kind):
    ids=state["plan"][kind][task]
    rows=ledger.matched(ref["p" if kind=="probe" else "v"],task,ids)
    if len(rows)!=len(ids):raise ValueError("Incomplete comparison for "+task+" "+kind)
    return rows


def public_rows(ledger,state,task,ref):
    return [dict(r,source_role="development_probe") for r in select_rows(ledger,state,task,ref,"probe")]


def review_record(study,state,n,record,audit):
    base=study/"reviews"/f"round-{n:02d}"
    save(base/"audit.json",audit)
    record["audit_sha256"]=sha((base/"audit.json").read_bytes())
    state["rounds"].append(record)
    state["active"]=None


def generate_seed(args,ledger,legacy,tasks,dev):
    study=ledger.dir
    protocol=preregister(dev)
    raw,images,_=seed_input(args.repo,legacy)
    raw["skills"].update(NEW_API)
    raw["contract"].pop("optional_diagnosis",None)
    raw["optional_field"]="Optional diagnosis is a text note. Each main is standalone; an optional shared helper may be supplied under shared_helper."
    raw["shared_helper_contract"]="If used, shared_helper uses def run(api, skills, task_meta); only public skills, real costs, no recursion. Initially identical binding for all four tasks."
    base=(study/"locks/reviewer-public.pem").read_bytes()
    marker=study/"v3-study.json"
    if not marker.exists():
        save(marker,{"nonce":secrets.token_hex(24),"code":validate_release(args),"reviewer_key_sha":sha(base),
                     "gemini_thread":args.gemini_thread,"source_lock":source_lock(args.repo)})
    locks=read(marker)
    if locks["code"]!=validate_release(args) or locks["reviewer_key_sha"]!=sha(base) or locks["gemini_thread"]!=args.gemini_thread:
        raise ValueError("Freeze changed during seed preparation")
    directory=study/"proposals"/"seed"
    answer=dispatch(directory,raw,images,args.key,legacy)
    def accepted(record):
        if record["finish_reason"]!="stop":raise ValueError("Incomplete seed generation")
        parsed=normalize(parse_object(record["text"]));note=parsed.pop("diagnosis",None)
        if note is not None and not isinstance(note,str):raise ValueError("Expected text diagnosis")
        helper=parsed.pop("shared_helper",EMPTY_HELPER)
        modules=seed_sources(parsed)
        return save_bindings(study,{t:{"task":m.decode(),"helper":helper} for t,m in modules.items()})
    try:key=accepted(answer)
    except (ValueError,SyntaxError,TypeError) as exc:
        repair=dict(raw,prior_output=answer["text"],static_error=str(exc),repair_scope="One static-only correction; no simulator outcomes or demonstrations.")
        save(directory/"static-error.json",{"reason":str(exc)})
        second=dispatch(study/"proposals"/"seed-static-repair",repair,images,args.key,legacy)
        confirm_model(answer,second)
        key=accepted(second)
    ref={"bundle":key,"p":"baseline","v":"baseline"}
    state={"schema":"air5023-v3","env":{"runtime_lock":read(args.release/"runtime.json"),"backend":"libero"},
           "campaign_nonce":locks["nonce"],"gemini_thread":locks["gemini_thread"],"reviewer_key_sha":locks["reviewer_key_sha"],
           "baseline":key,"champion":key,"champion_ref":{t:dict(ref) for t in TASKS},"pool":{t:[dict(ref)] for t in TASKS},
           "plan":protocol,"rounds":[],"active":None,"frozen":False,
           "circuit":{"blocked":False,"key":None,"consecutive":0,"resumptions":[]}}
    ledger.save_state(state)


def confirm_model(seed,answer):
    if not same_model_identity({"model_identity":seed["advertised_family"],"returned_model":seed["returned_model"]},
                               {"model_identity":answer["advertised_family"],"returned_model":answer["returned_model"]}):
        raise ValueError("Provider reported a changed model identity")


def baseline(args,ledger,state,episodes,tasks):
    if state.get("baseline_report"):return state["baseline_report"]
    smoke=run_batch(ledger,state,"smoke",state["plan"]["smoke"],state["baseline"],episodes,tasks,args)
    result=shared_v0_smoke(smoke,"libero")
    save(ledger.dir/"smoke.json",result)
    if not result["passed"]:raise ValueError("Integrity check on the shared baseline failed")
    rows=run_batch(ledger,state,"baseline",state["plan"]["baseline"],state["baseline"],episodes,tasks,args)
    if not all(r["status"]=="scored" for r in rows) or len(rows)!=100:raise ValueError("Incomplete baseline")
    report=summarize_physical(rows)
    save(ledger.dir/"baseline-physical.json",report)
    state["baseline_report"]=report;ledger.save_state(state)
    return report


def offers(study,state):
    approved={}
    for t,ref in state["champion_ref"].items():
        if ref["p"]=="baseline":continue
        source=load_bindings(study,ref["bundle"])[1][t]["helper"]
        if source!=EMPTY_HELPER:approved[sha(source)]=source
    return approved


def history(state,task):
    return [r["public_note"] for r in state["rounds"] if r["task"]==task and "public_note" in r][-3:]


def case_summary(study,rows):
    # Only the selected eight public episodes or their previously released parents enter this artifact.
    from feedback_v2 import inspect_probe, operation_trace
    out=[]
    for i,row in enumerate(rows):
        described=inspect_probe(study,row["task"],row,i)
        calls=operation_trace(described["events"])["calls"]
        motion=[c for c in calls if c["operation"] in ("pick","place","open_drawer","carry_segment","observe_container")]
        out.append({"slot":described["summary"]["slot"],"official":row["result"]["official"]["success_1_0x"],
                    "stage":row["result"]["process"]["prefix_by_target"],"blocking":short_failure(described["summary"]["blocking_failure"]),
                    "last_manipulation":short_call(motion[-1]) if motion else None,"last_call":short_call(calls[-1]) if calls else None})
    return out


def propose(args,ledger,state):
    study=ledger.dir
    if not state.get("baseline_report"):raise ValueError("Baseline required")
    totals=state["baseline_report"]["totals"]
    if not (totals["standard"] and totals["one_physical_subgoal"]):raise ValueError("Baseline capability floor unmet")
    next_allowed(study,state)
    n=len(state["rounds"])+1
    public_by={t:public_rows(ledger,state,t,state["pool"][t][-1]) for t in TASKS}
    task=choose_task(state["rounds"],public_by)
    parent=state["pool"][task][-1];champ=state["champion_ref"][task]
    old=load_bindings(study,parent["bundle"])[1][task]
    directory=study/"feedback"/f"round-{n:02d}"
    if not directory.exists():
        export_feedback(study,directory,task=task,parent=parent["bundle"],parent_sha=sha(old["task"]),source=old["task"],
                        rows=public_by[task],baseline=parent["p"]=="baseline",contrast=True)
    offered=offers(study,state)
    body,images,_=compact(directory/"feedback.json",old["helper"],offered,history(state,task))
    proposal=study/"proposals"/f"round-{n:02d}"
    answer=dispatch(proposal,body,images,args.key,args.legacy)
    confirm_model(read(study/"proposals/seed/completion.json"),answer)
    record={"number":n,"task":task,"parent":parent,"champion_before":champ,"request_sha":answer["wire_sha256"],
            "usage":answer["usage"],"provider_id":answer["id"]}
    try:
        if answer["finish_reason"]!="stop":raise ValueError("Proposal output truncated")
        parsed=normalize(parse_object(answer["text"]))
        new,diff,note=candidate(old,parsed,task,offered)
        # Preserve the current champion of every other task even when the true parent is an exploratory branch.
        all_sources=load_bindings(study,state["champion"])[1];all_sources[task]=new
        version=save_bindings(study,all_sources);module=load_bindings(study,version)[0][task]
        seen={load_bindings(study,state["baseline"])[0][task]}|{r["module"] for r in state["rounds"] if r["task"]==task and "module" in r}
        if module in seen:raise ValueError("Duplicate executable policy already evaluated")
        immutable(proposal/"change.diff",diff.encode())
        save(proposal/"generation-note.json",note)
        record.update(module=module,bundle=version,hypothesis=parsed["hypothesis"],expected_stage=parsed["expected_stage"],
                      diff_sha256=sha(diff))
    except (TypeError,ValueError,SyntaxError,KeyError) as exc:
        record.update(kind="rejected",reason=str(exc),resets=0,
                      public_note={"round":n,"reason":str(exc),"simulated":False})
        audit={"round":n,"task":task,"outcome":"rejected before any reset","reason":str(exc),
               "usage":answer["usage"],"model_proposal":answer["text"],"request_sha":record["request_sha"],
               "parent_public":case_summary(study,public_by[task])}
        review_record(study,state,n,record,audit);ledger.save_state(state);return
    state["active"]=record;ledger.save_state(state)


def evaluate(args,ledger,state,episodes,tasks):
    study=ledger.dir;rec=state["active"];n=rec["number"];task=rec["task"]
    ref={"bundle":rec["bundle"],"p":f"r{n:02d}p","v":f"r{n:02d}v"}
    for typ,phase in (("probe",ref["p"]),("validation",ref["v"])):
        run_batch(ledger,state,phase,state["plan"][typ][task],ref["bundle"],episodes,tasks,args)
    pub=public_rows(ledger,state,task,ref);validation=select_rows(ledger,state,task,ref,"validation")
    def against(other):
        return compare(public_rows(ledger,state,task,other),pub,select_rows(ledger,state,task,other,"validation"),validation)
    from_parent=against(rec["parent"]);from_champ=against(rec["champion_before"])
    current=state["champion_ref"][task]
    old_pool=list(state["pool"][task])
    if from_champ["promoted"]:
        state["champion"]=ref["bundle"];state["champion_ref"][task]=ref;state["pool"][task]=[ref]
    elif from_parent["retained"] and from_champ["retained"]:
        state["pool"][task]=[current,ref]
    elif len(old_pool)>1:
        state["pool"][task]=[current]
    rec.update(kind="evaluated",resets=24,against_parent=from_parent,against_champion=from_champ,
               helper_available=from_champ["promoted"] and load_bindings(study,ref["bundle"])[1][task]["helper"]!=EMPTY_HELPER)
    rec["public_note"]={"round":n,"hypothesis":rec["hypothesis"][:420],"expected_stage":rec["expected_stage"],
                        "public_paired":from_parent["public"]}
    folder=study/"proposals"/f"round-{n:02d}"
    audit={"round":n,"task":task,"request_sha":rec["request_sha"],"usage":rec["usage"],"hypothesis":rec["hypothesis"],
           "reflection":read(folder/"generation-note.json"),"diff":(folder/"change.diff").read_text(),
           "parent_public":case_summary(study,public_rows(ledger,state,task,rec["parent"])),"candidate_public":case_summary(study,pub),
           "against_parent":from_parent,"against_champion":from_champ,"champion_after":state["champion_ref"][task],
           "pool_after":state["pool"][task],"total_reservations":ledger.count()}
    review_record(study,state,n,rec,audit);ledger.save_state(state)


def run(args):
    args.repo=args.repo.resolve();args.release=args.release.resolve();args.workspace=args.workspace.resolve()
    args.legacy=args.legacy.resolve();sys.path.insert(0,str(args.repo))
    validate_release(args)
    legacy=load_legacy(args.legacy);tasks,dev=legacy.read_protocol(args.repo);episodes={e["episode_id"]:e for e in dev}
    study=args.workspace/"runs"/"formal-v3";study.mkdir(parents=True,exist_ok=True)
    if args.action=="status":
        with closing(Ledger(study,readonly=True)) as ledger:
            state=ledger.get_state() or {};return {"resets":ledger.count(),"rounds":state.get("rounds",[]),"active":state.get("active"),"frozen":state.get("frozen")}
    with legacy.writer(study),closing(Ledger(study)) as ledger:
        state=ledger.get_state()
        if not state and args.action!="seed":raise ValueError("Initialize the shared seed first")
        if not state:
            immutable(study/"locks/reviewer-public.pem",args.reviewer_key.read_bytes())
            generate_seed(args,ledger,args.legacy,tasks,dev);state=ledger.get_state()
        locks=read(study/"v3-study.json")
        if locks["source_lock"]!=source_lock(args.repo) or locks["code"]!=validate_release(args):raise ValueError("Frozen code or harness changed")
        if args.action=="seed":return {"baseline":state["baseline"],"resets":ledger.count()}
        if args.action=="baseline":return baseline(args,ledger,state,episodes,tasks)
        if args.action=="round":
            if state["frozen"]:raise ValueError("Campaign already frozen")
            next_allowed(study,state)
            if not state["active"]:propose(args,ledger,state)
            if state["active"]:evaluate(args,ledger,state,episodes,tasks)
            return state["rounds"][-1]
        if not state["rounds"] or state["active"]:raise ValueError("Cannot freeze an unfinished experiment")
        decisions=[verify_review(study,state,n+1) for n in range(len(state["rounds"]))]
        if len(decisions)!=10 and decisions[-1]=="continue":raise ValueError("No signed early stop")
        state["frozen"]=True;ledger.save_state(state)
        rows=run_batch(ledger,state,"final",state["plan"]["final"],state["champion"],episodes,tasks,args)
        if len(rows)!=100 or any(r["status"]!="scored" for r in rows):raise ValueError("Incomplete final evaluation")
        report=summarize_physical(rows);save(study/"final-physical.json",report)
        return {"rounds":len(decisions),"total_reservations":ledger.count(),"baseline":state["baseline_report"],"final":report}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("seed","baseline","round","finish","status"))
    for name in ("repo","release","workspace","legacy","key","reviewer-key"):
        parser.add_argument("--"+name,type=Path,required=name not in ("key","reviewer-key"))
    parser.add_argument("--gemini-thread")
    parser.set_defaults(retry_incomplete=False,mock_frames=False)
    print(json.dumps(run(parser.parse_args()),ensure_ascii=False,indent=1))
