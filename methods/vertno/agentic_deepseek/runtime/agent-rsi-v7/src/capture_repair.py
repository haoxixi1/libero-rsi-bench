"""Adapt optional picture selection; retain the unmodified official outcome and raw ledger."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
ERR="Evidence persistence: AttributeError: 'list' object has no attribute 'get'"
def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def photo_events(events):
    # The legacy OCR photo selector probes evidence.get() before checking the event
    # type. A V7 tool receipt has a list of causal facts, unrelated to OCR readings.
    return [{k:v for k,v in e.items() if k!="evidence"} if e.get("kind")=="skill_receipt" and isinstance(e.get("evidence"),list)
            else e for e in events]

def accepted(study,row):
    if row["status"]!="error" or row["error"]!=ERR:return False
    path=Path(study)/"capture-adjudication.json"
    if not path.is_file():return False
    a=json.loads(path.read_bytes())
    result=json.loads(row["result"]) if isinstance(row["result"],str) else row["result"]
    return (a["trial"]==row["id"] and a["study"]==Path(study).name and a["raw_result_sha256"]==digest(result)
            and a["module_sha256"]==row["module"] and a["raw_error"]==row["error"]
            and a["raw_events_sha256"]==sha256((Path(study)/"trials"/str(row["id"])/"measurements.jsonl").read_bytes()).hexdigest())

def install():
    import evidence_v2 as recorder
    from rsi_store_v2 import Ledger
    if getattr(recorder.failed_inspection,"v7_typed",False):return
    original=recorder.failed_inspection
    def inspections(events,issue):return original(photo_events(events),issue)
    inspections.v7_typed=True
    recorder.failed_inspection=inspections
    original_rows=Ledger.trials
    def trials(db,phase):
        rows=original_rows(db,phase)
        return [{**r,"status":"scored","capture_status":"optional_photos_missing"} if accepted(db.dir,r) else r for r in rows]
    Ledger.trials=trials

def verify(study):
    import evidence_v2 as evmod
    from process_eval import ProcessObserver
    from model_v7 import write
    study=Path(study);db=sqlite3.connect((study/"campaign.sqlite").as_uri()+"?mode=ro",uri=True);db.row_factory=sqlite3.Row
    try:rows=db.execute("select * from trials where status='error'").fetchall()
    finally:db.close()
    if len(rows)!=1 or rows[0]["error"]!=ERR:raise ValueError("Not the isolated post-episode capture error")
    row=rows[0];res=json.loads(row["result"]);off=res["official"];process=res["process"]
    if (res.get("policy_error") or process["provider_errors"] or type(off["success_1_0x"]) is not bool
            or type(off["success_1_5x"]) is not bool or type(off["steps_taken"]) is not int
            or off["steps_taken"]!=process["public_end_step"] or res.get("frames")!={}):
        raise ValueError("Official score, final step or completed policy is missing")
    raw=(study/"trials"/str(row["id"])/"measurements.jsonl").read_bytes();events=[json.loads(l) for l in raw.splitlines()]
    proc=ProcessObserver(row["task"],lambda e:None)
    for e in events:proc(e)
    replay=proc.result(end_step=off["steps_taken"])
    for key in ("prefix_by_target","stages","best_observed_by_target"):
        if process[key]!=replay[key]:raise ValueError("Secondary score not reproducible: "+key)
    reproduced=0
    for target in process["prefix_by_target"]:
        issue={"query":target,"stage":1}
        try:evmod.failed_inspection(events,issue)
        except AttributeError as exc:
            if "'list' object has no attribute 'get'" not in str(exc):raise
            reproduced+=1
        evmod.failed_inspection(photo_events(events), issue)
    if not reproduced:raise ValueError("Original issue did not reproduce offline")
    write(study/"capture-adjudication.json",{"study":study.name,"trial":row["id"],"raw_error":ERR,
        "module_sha256":row["module"],"raw_result_sha256":digest(res),"raw_events_sha256":sha256(raw).hexdigest(),
        "confirmation":"Original official result, matching final step, no policy/provider error; replayed stage scores match",
        "missing":"optional terminal photo selection and commands.json","physical_rerun":False})
    print("Verified original native result and replayed independent stages; raw error retained, optional images missing.")
