"""Qualification for the four registered option-A engineering starts."""
import json
import sqlite3
from pathlib import Path

PARENT="5c053401c9070b3832e01ef8cf2f15ea9277ad73b83cb53eccdd1ea73220f4f9"
ROSTER=("dev_028","dev_028","dev_051","dev_003")
TASKS=("object","object","goal","spatial")


def result_pass(rows):
    if len(rows)!=len(ROSTER):return False
    for i,(r,eid,task) in enumerate(zip(rows,ROSTER,TASKS)):
        off=r["official"];proc=r["process"]
        if (r["eid"]!=eid or off["episode_id"]!=eid or off["split"]!="dev" or off["task_key"]!=task+"_t0" or r["task"]!=task
                or r["status"]!="scored" or r["policy_error"] or proc["issues"] or proc["provider_errors"]
                or off["macro_turns"]>15):return False
        if i<3 and (off["success_1_0x"] is not True or off["success_1_5x"] is not True):return False
    return rows[0]["official"]==rows[1]["official"] and rows[0]["process"]["prefix_by_target"]==rows[1]["process"]["prefix_by_target"]


def passed(workspace,key):
    folder=Path(workspace)/"option-a"
    def read(p):return json.loads((folder/p).read_bytes())
    if key==PARENT or not folder.is_dir():return False
    try:
        lock=read("preregistration.json")
        if (lock["parent"]!=PARENT or lock["release_sha"]!=key or lock["roster"]!=list(ROSTER) or lock["limit"]!=4
                or lock["black_bowl_gate"] is not False):return False
        db=sqlite3.connect((folder/"reservations.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        try:records=db.execute("select slot,eid,release,status from trials order by slot").fetchall()
        finally:db.close()
        if records!=[(i,eid,key,"scored") for i,eid in enumerate(ROSTER,1)]:return False
        rows=[read(f"verify/{i:02d}-{eid}/result.json") for i,eid in enumerate(ROSTER,1)]
        summary=read("verify/summary.json")
        return (summary["passed"] is True and summary["release_sha"]==key and summary["reservations"]==4
                and all(row["release"]==key for row in rows) and result_pass(rows)
                and (folder/"verify/01-dev_028/commands.json").read_bytes()==(folder/"verify/02-dev_028/commands.json").read_bytes())
    except (OSError,ValueError,KeyError,IndexError,TypeError,sqlite3.Error):
        return False
