"""Calculate the public engineering gate from raw trial records of one frozen release."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sqlite3


def read(p):return json.loads(p.read_bytes())


def measure(branch,tag):
    from rsi_store_v2 import encode
    release=branch/"releases"/tag[:12]
    if hashlib.sha256((release/"manifest.json").read_bytes()).hexdigest()!=tag:
        raise ValueError("Wrong engineering substrate")
    reg=read(release/"offline.json")
    if reg["release"]!=tag or not reg["passed"] or reg["tests"]<25:
        raise ValueError("Insufficient offline regression")
    folder=branch/"engineering"
    db=sqlite3.connect((folder/"reservations.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        total=db.execute("select count(*) from trials").fetchone()[0]
        trial_rows=db.execute("select label,slot,eid,status from trials where tag=? order by id",(tag,)).fetchall()
    finally:db.close()
    if total>26:
        raise ValueError("Public engineering reset limit exceeded")
    rows=[];summaries=[]
    paired=defaultdict(list)
    for label,slot,eid,status in trial_rows:
        dest=folder/label/(str(slot+1).zfill(2)+"-"+eid)
        if not (dest/"result.json").is_file():
            continue
        row=read(dest/"result.json")
        if row["status"]!=status or row["eid"]!=eid or row["release"]!=tag:
            raise ValueError("Unmatched engineering artifact")
        rows.append(row)
        if status=="scored":
            trace=hashlib.sha256((dest/"commands.json").read_bytes()).hexdigest()
            if trace!=row["commands_sha256"]:
                raise ValueError("Altered commands")
            paired[eid].append(trace)
        summaries.append({"eid":eid,"task":row["task"],"status":status,"prefix":row["process"]["prefix_by_target"],
                          "standard":row["official"]["success_1_0x"],"extended":row["official"]["success_1_5x"],
                          "command_sha":row["commands_sha256"]})
    def native(row):
        return row["official"]["success_1_0x"] is True and row["official"]["success_1_5x"] is True
    def P(row,key):return row["process"]["prefix_by_target"].get(key,0)
    clean=all(r["status"]=="scored" and not r["policy_error"] and not r["process"]["provider_errors"] and not r["process"]["issues"] for r in rows)
    bowls=[r for r in rows if r["task"]=="spatial"]
    cans=[r for r in rows if r["task"]=="long"]
    from engineering_v5 import FINAL_ROSTER
    earlier=branch/"reports/engineering-endpoint.json"
    decision=branch/"evidence/gemini-332-can-final.json"
    if (hashlib.sha256(earlier.read_bytes()).hexdigest()!="dfb235de095cd254192fbbee3f7a1b0454298a205c9801a60916d6ec02469181"
            or not read(decision)["run"].endswith(":332")):
        raise ValueError("Missing original 20-reset verdict or prospective final-can approval")
    def entered_place(row):
        label,slot,eid,_=next(x for x in trial_rows if x[2]==row["eid"])
        events=[json.loads(line) for line in (folder/label/(str(slot+1).zfill(2)+"-"+eid)/"measurements.jsonl").read_bytes().splitlines()]
        return any(e.get("kind")=="skill_receipt" and e.get("operation")=="place" for e in events) or any(e.get("kind")=="placement_trace" for e in events) or native(row)
    wsl=branch/"evidence"/("wsl-regression-"+tag[:12]+".json")
    remote=read(release/"offline.json")
    conditions={"final_registered_roster":total==26 and [r["eid"] for r in rows]==FINAL_ROSTER,
                "complete_and_clean":len(rows)==len(trial_rows)==len(FINAL_ROSTER) and clean,
                "both_offline_zero_skips":wsl.is_file() and read(wsl)==remote and not remote["skipped"] and remote["tests"]>=109,
                "same_start_same_commands":len(paired["dev_089"])==2 and len(set(paired["dev_089"]))==1,
                "drawer_native":any(r["eid"]=="dev_051" and native(r) for r in rows),
                "single_native":any(r["eid"]=="dev_028" and native(r) for r in rows),
                "bowl_native":any(r["eid"]=="dev_004" and native(r) for r in bowls),
                "can_lift_then_place_attempt":any(max(P(r,"alphabet soup"),P(r,"tomato sauce"))>=3 and entered_place(r) for r in cans)}
    return {"substrate":tag,"all_engineering_resets":total,"conditions":conditions,"passed":all(conditions.values()),
            "original_twenty_gate_passed":read(earlier)["preregistered_verdict"]["passed"],"rows":summaries}


def verify(branch,tag,require_release=False):
    result=measure(branch,tag)
    if not result["passed"]:
        raise ValueError("Public engineering gate incomplete: "+str(result["conditions"]))
    final=branch/"evidence"/("freeze-"+tag[:12]+".json")
    if require_release:
        gate=read(final)
        if (gate["substrate"]!=tag or gate["result"]!=result or len(gate.get("reviewer_sha256",""))!=64 or
                hashlib.sha256((final.parent/gate["reviewer_source"]).read_bytes()).hexdigest()!=gate["reviewer_sha256"]):
            raise ValueError("Missing or changed genuine freeze review")
    return tag
