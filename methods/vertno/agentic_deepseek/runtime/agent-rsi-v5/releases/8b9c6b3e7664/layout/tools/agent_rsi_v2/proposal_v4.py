"""Apply the shared V4 baseline entry criterion, then the frozen V3 candidate/promotion mechanism."""
from campaign_v3 import (TASKS, candidate, case_summary, choose_task, confirm_model, history, immutable,
                         load_bindings, normalize, offers, parse_object, public_rows, read, review_record,
                         save, save_bindings, sha)
from cloud_v3 import dispatch
from feedback_v31 import export_feedback
from feedback_v4 import compact
from round_gate_v3 import next_allowed


def eligible(totals):
    return totals["episodes"] == 100 and (totals["standard"] > 0 or totals["extended"] > 0 or totals["one_physical_subgoal"] > 0)


def propose(args,ledger,state):
    study=ledger.dir
    if not state.get("baseline_report"):raise ValueError("Baseline required")
    totals=state["baseline_report"]["totals"]
    if not eligible(totals):raise ValueError("Fresh baseline has no verified physical or native success")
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
