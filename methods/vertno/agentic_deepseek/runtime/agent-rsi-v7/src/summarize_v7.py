"""Join accepted policies across disjoint tasks and count each start once."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap_v7 as boot
from audit_v7 import overview
from pilot_v7 import PUBLIC
from round_v7 import metrics,proposal_text
from model_v7 import write

def describe_round(root,n):
    folder=root/"model"/f"round-{n:02}";snap=json.loads((root/"results"/f"round-{n:02}.json").read_bytes())
    completion=json.loads((folder/"completion.json").read_bytes());s,_=proposal_text(completion["text"])
    answer=json.loads(s);answer=answer.get("reply",answer)
    req=json.loads((folder/"request.json").read_bytes())
    prompt=json.loads((folder/"prompt.json").read_bytes())
    return {"number":n,"task":snap["task"],"promoted":snap["promoted"],"public":snap["public"],"holdout":snap["holdout"],
            "hypothesis":answer.get("hypothesis"),"reflection":answer.get("reflection"),"diff":(folder/"change.diff").read_text(),
            "parent_sha256":answer.get("parent_sha256"),"source_sha256":snap["source_sha256"],
            "prior_public_attempts":len(prompt["prior_public_attempts"]),"public_slots":[x["slot"] for x in prompt["public_cases"]],
            "frame_deltas":[a["origins"][0]["delta_steps"] for a in prompt["attachment_index"]],
            "provider_usage":completion["usage"],"input_chars":req["input_text_chars"],"image_count":len(req["images"])}

def main():
    boot.setup();root=boot.V7
    rounds=[describe_round(root,n) for n in (1,2,3)]
    gate=json.loads((root/"results/agent-gate.json").read_bytes());held=gate["heldout"]
    results={}
    for task,ids in PUBLIC.items():
        winner=next((r for r in reversed(rounds) if r["task"]==task and r["promoted"]),None)
        fixed=root/"runs/agent-public";incumbent=root/"runs"/f"r{winner['number']:02}-{task}" if winner else fixed
        old=overview(fixed,ids);new=overview(incumbent,ids)
        result={"public":metrics(old,new),"selected_round":winner["number"] if winner else 0}
        if task in held:
            fixed=root/"runs"/("control-"+task)
            old=overview(fixed,held[task]);new=overview(incumbent if winner else fixed,held[task])
            result["holdout"]=metrics(old,new)
        results[task]=result
    elapsed=0;starts=[];ends=[];ledger={}
    from capture_repair import accepted
    for file in sorted((root/"runs").glob("*/campaign.sqlite")):
        db=sqlite3.connect(file.as_uri()+"?mode=ro",uri=True)
        db.row_factory=sqlite3.Row
        try:
            rows=db.execute("select * from trials").fetchall()
            rescored=[r for r in rows if accepted(file.parent,r)]
            scored=[r for r in rows if r["status"]=="scored"]+rescored
            for r in scored:
                elapsed+=json.loads(r["result"])["wall_sec"];starts.append(datetime.fromisoformat(r["started"]));ends.append(datetime.fromisoformat(r["ended"]))
            ledger[file.parent.name]={"scored":len(scored),"reservation_without_scored_result":len(rows)-len(scored),
                                      "completed_without_optional_photos":len(rescored),
                                      "episode_seconds":round(sum(json.loads(r["result"])["wall_sec"] for r in scored),1)}
        finally:db.close()
    calls=[]
    for f in sorted((root/"model").glob("*/completion.json")):
        z=json.loads(f.read_bytes());calls.append({"phase":f.parent.name,"id":z["id"],"family":z["advertised_family"]["family"],
            "input_tokens":z["usage"]["prompt_tokens"],"output_tokens":z["usage"]["completion_tokens"]})
    summary={"rounds":rounds,"selected_agent_vs_RSI":results,"scored_by_cohort":ledger,"model_calls":calls,
             "scored_simulations":sum(v["scored"] for v in ledger.values()),"sum_episode_seconds":round(elapsed,1),
             "first_to_last_scored_cohort_wall_seconds":round((max(ends)-min(starts)).total_seconds(),1),
             "overall_start_utc":min(starts).isoformat(),"overall_end_utc":max(ends).isoformat(),
             "note":"One engineering reservation failed in recorder setup before env.reset. One completed blind control has an intact official result and independently replayed process stages but lacks optional end-of-episode photos and commands.json. Its original database error is retained. No physical rerun for that trial."}
    write(root/"results/summary.json",summary)
    print(json.dumps({k:summary[k] for k in ("scored_simulations","sum_episode_seconds","first_to_last_scored_cohort_wall_seconds")}))
if __name__=="__main__":main()
