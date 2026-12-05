"""Paired start-level audit, using measured motion in addition to official completion."""
from collections import Counter
from hashlib import sha256
from math import dist
from pathlib import Path
import json
import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilot_v7 import PUBLIC,OLD
import bootstrap_v7 as boot

def read_rows(study,ids,strict=True):
    path=study/"campaign.sqlite"
    if not path.is_file():return {}
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True);db.row_factory=sqlite3.Row
    try:
        rows={}
        for eid in ids:
            r=db.execute("select * from trials where phase='baseline' and eid=? order by attempt desc limit 1",(eid,)).fetchone()
            from capture_repair import accepted
            if not r or (r["status"]!="scored" and not accepted(study,r)):
                if strict:raise ValueError(f"{study.name} {eid} not scored")
                continue
            folder=study/"trials"/str(r["id"])
            log=folder/"measurements.jsonl"
            events=[json.loads(l) for l in log.read_bytes().splitlines()] if log.exists() else []
            result=json.loads(r["result"])
            rows[eid]=(folder,result,events)
        return rows
    finally:db.close()

def values(e,names):
    return {k:e[k] for k in names.split() if k in e and e[k] is not None}

def measure(result,events):
    lifts={}; drawer=[]; travel=[]; first=None; obstacle=[]
    for e in events:
        kind=e["kind"]
        if kind=="lift" and all(e.get(x) is not None for x in ("object_before_xyz","object_after_xyz","eef_before_xyz","eef_after_xyz")):
            current={key:round((e[f"{p}_after_xyz"][2]-e[f"{p}_before_xyz"][2])*1000,1)
                     for key,p in (("object_rise_mm","object"),("hand_rise_mm","eef"))}
            current.update(values(e,"same_id wrist_between contact_verified step"))
            lifts.setdefault(e.get("query","unknown"),[]).append(current)
        if kind=="drawer_motion" and e.get("relative_xyz") and e.get("outward_unit"):
            seq=e["relative_xyz"];axis=e["outward_unit"]
            if len(seq)>=2:
                mm=1000*sum((end-start)*v for start,end,v in zip(seq[0],seq[-1],axis))
                drawer.append({"step":e["step"],"relative_handle_mm":round(mm,1)})
        if kind=="motion_check" and (e.get("phase","").startswith("carry") or e.get("phase")=="move"):
            if e.get("phase","").startswith("carry") and e.get("eef_xyz") is not None:
                travel.append(values(e,"step phase status eef_xyz residual_m path_clear"))
        if kind=="carry_obstacle_witness":
            obstacle.append(values(e,"step fraction points goal_xyz start_xyz call_id"))
    calls=[values(e,"operation call_id start_step end_step step macros_used macro_before macro_after command_issued status reason arguments") for e in events if e["kind"] in ("skill_receipt","v7_terminal_close")]
    place_hand=[];positions={};begins={};survey_steps=set()
    for e in events:
        if e["kind"]=="skill_receipt":
            for key,ts in (("before","start_step"),("after","end_step")):
                if e.get(key,{}).get("eef_xyz") is not None:
                    positions[e[ts]]=e[key]["eef_xyz"]
        if e["kind"]=="v7_call_begin":
            begins[e["call_id"]]=e["step"]
        if e["kind"]=="motion_check" and e.get("phase","").startswith("survey") and e.get("status")=="arrived":
            survey_steps.add(e["step"])
        if e["kind"]=="skill_receipt" and e.get("operation")=="place":
            v=e.get("before",{}).get("eef_xyz");w=e.get("after",{}).get("eef_xyz")
            if v and w:place_hand.append(round(1000*dist(v[:2],w[:2]),1))
        if e["kind"]=="v7_terminal_close" and e.get("operation")=="place":
            v=positions.get(begins.get(e.get("call_id")));w=e.get("eef_xyz")
            if v and w:place_hand.append(round(1000*dist(v[:2],w[:2]),1))
    src=result["official"];proc=result["process"]
    return {"standard":bool(src["success_1_0x"]),"extended":bool(src["success_1_5x"]),
            "steps":src.get("steps_taken"),"prefix":proc["prefix_by_target"],"best_observed":proc.get("best_observed_by_target"),
            "object_test_lifts":lifts,"handle_travel":drawer,"max_handle_mm":max((r["relative_handle_mm"] for r in drawer),default=None),
            "place_hand_xy_mm":place_hand,"arrived_survey_steps":sorted(survey_steps),"carry_measurements":travel,"obstacle":obstacle,
            "cost_macros":result.get("cost",{}).get("macro_turns",result.get("official",{}).get("macro_turns")),
            "calls":calls,"policy_error":result.get("policy_error")}

def overview(study,ids,strict=True):
    return {eid:measure(res,ev) for eid,(_,res,ev) in read_rows(study,ids,strict).items()}

def screen(before,after):
    issues=[];gains=[]
    def flag(k,a,b):
        if a!=b:(issues if b<a else gains).append({"measure":k,"old":a,"new":b})
    for k in ("standard","extended"):flag(k,int(before[k]),int(after[k]))
    for t,v in before["prefix"].items():flag(t+" stage",v,after["prefix"].get(t,0))
    # 12 mm is the controller's position tolerance, used here only to flag movement for review.
    # It does not change the official score or the stage judgments.
    for k,v,w in (("relative drawer mm",before["max_handle_mm"] or 0,after["max_handle_mm"] or 0),):
        if abs(v-w)>.012*1000:flag(k,v,w)
    if after["policy_error"]:issues.append({"measure":"runtime error","new":after["policy_error"]})
    return {"declines":issues,"gains":gains}

def compact_summary(m):
    return {k:v for k,v in m.items() if k in ("standard","extended","prefix","object_test_lifts","max_handle_mm","place_hand_xy_mm","arrived_survey_steps","policy_error")}

def compare_public(strict=True):
    ids=sum(PUBLIC.values(),[])
    old=overview(OLD,ids);new=overview(boot.V7/"runs/agent-public",ids,strict)
    return {t:[{"eid":i,"previous":old[i],"current":new[i],**screen(old[i],new[i])} for i in ids_t if i in new] for t,ids_t in PUBLIC.items()}

if __name__=="__main__":
    pairs=compare_public(strict="--partial" not in sys.argv)
    for t,rows in pairs.items():
        print(t,[(r["eid"],r["previous"]["prefix"],r["current"]["prefix"],r["current"]["standard"],r["current"]["max_handle_mm"],[(v["measure"],v.get("old"),v.get("new")) for v in r["declines"]]) for r in rows])
    if "--partial" not in sys.argv:
        boot.setup()
        from model_v7 import write
        write(boot.V7/"results/paired-agent.json",pairs)
