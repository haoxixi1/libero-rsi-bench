"""Extract public V8 evidence and pair the native scores with the already-scored V7 starts."""
import json
import sqlite3
from pathlib import Path
from run_v8 import ROOT, OLD, setup


def selected(row, fields):
    return {k:row[k] for k in fields.split() if k in row}


def execution(study, rows):
    from feedback import failed_samples
    result={}
    for eid,(folder,record,events) in rows.items():
        native=record["official"]
        acquisitions=[]
        actions=[]
        starts={e["call_id"]:e for e in events if e["kind"]=="v7_call_begin"}
        motions={}
        for event in events:
            if event["kind"]=="motion_check":
                motions.setdefault(event.get("call_id"),[]).append(event)
        for e in events:
            k=e["kind"]
            if k=="identity" and e.get("query") in ("alphabet soup","tomato sauce"):
                proof=e.get("evidence",{})
                readings=proof.get("wrist_evidence",{}).get("readings",{})
                words=[r.get("visible_words") for r in readings.values() if r.get("product")==e["query"] and r.get("visible_words")]
                acquisitions.append({"step":e["step"],"query":e["query"],"id":e["track_id"],"method":e.get("method"),
                                     "words":words or proof.get("assembled_words") or []})
            if k in ("skill_receipt","v7_terminal_close"):
                action=selected(e,"operation step call_id arguments status reason macro_before macro_after")
                entry=starts.get(e.get("call_id"))
                if entry is not None:
                    action.update(arguments=entry["arguments"],start_step=entry["step"])
                residuals=failed_samples(motions.get(e.get("call_id"),[]))
                if residuals:
                    action["motion_residuals"]=residuals
                if k=="v7_terminal_close":
                    action["official_success_at_end"]=e.get("official_success")
                if e.get("operation")=="detect_3d" and isinstance(e.get("tool_return"),list):
                    action["choices"]=[selected(x,"id label score verified_product") for x in e["tool_return"]]
                else:
                    value=e.get("tool_return")
                    if isinstance(value,dict):
                        action["returned"]=selected(value,"id verified verified_product matched_query ocr_text state track_id opening_m step "
                                                   "ok issued residual_m angle_rad macros_remaining status target_id first_id second_id reason")
                    elif isinstance(value,list):
                        action["returned"]=[selected(x,"source grasp_xyz rot_aa score min_opening_m id") for x in value if isinstance(x,dict)]
                    else:
                        action["returned"]=value
                actions.append(action)
        commands=json.loads((folder/"commands.json").read_bytes())
        command_trace=[selected(e,"kind step phase gripper goal_xyz track_id container_id container_xy anchor_step")
                       for e in events if e["kind"] in ("v8_command","v8_landing")]
        grips=[selected(e,"step track_id query source before_xyz after_xyz result") for e in events if e["kind"]=="v8_grip"]
        result[eid]={"standard":native["success_1_0x"],"extended":native["success_1_5x"],
                     "steps":native["steps_taken"],"macros":native["macro_turns"],
                     "official_success_step":native.get("sustained_success_step"),"last_command_step":commands[-1]["step"] if commands else None,
                     "tool_calls":actions,"command_trace":command_trace,"identified_packages":acquisitions,"grips":grips,
                     "legacy_stage":record["process"]["prefix_by_target"],"policy_error":record.get("policy_error"),
                     "provider_errors":record["process"]["provider_errors"],"sim_wall_sec":record.get("wall_sec")}
        if len(commands)!=native["macro_turns"]:raise ValueError("Macro mismatch "+eid)
    return result


def clock(study):
    db=sqlite3.connect((study/"campaign.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:return db.execute("select min(started),max(ended) from trials").fetchone()
    finally:db.close()


def compare():
    setup()
    from audit_v7 import read_rows
    from model_v7 import write
    from pilot_v7 import PUBLIC
    from round_v7 import PUBLIC_NAMES
    all_ids=sum(PUBLIC.values(),[])
    ref=OLD/"runs/agent-public"
    target=ROOT/"runs/agent"
    smoke=ROOT/"runs/same-code"
    cases={}
    groups=[("v7",ref,all_ids),("v8",target,all_ids),("same_policy",smoke,[v[0] for v in PUBLIC.values()])]
    for key,folder,ids in groups:
        data=execution(folder,read_rows(folder,ids))
        for eid,row in data.items():
            task=next(t for t,roster in PUBLIC.items() if eid in roster)
            slot=PUBLIC_NAMES[task][PUBLIC[task].index(eid)]
            cases.setdefault(eid,{"task":task,"slot":slot})[key]=row
    intervals={}
    for _,folder,_ in groups[1:]:
        intervals[folder.name]=clock(folder)
    write(ROOT/"results/matched-public.json",{"cases":cases,"clock":intervals})


if __name__=="__main__":compare()
