"""Validate the supplementary engineering results before opening any paid policy search."""
import json
from pathlib import Path
import sqlite3

PARENT="e0a6b948989d28c7325dbd62f52e69948c2dd7abf019840dfdb9719b2b321cb8"
ROSTER={"diagnose":["dev_028","dev_011"],"verify":["dev_028","dev_028","dev_011","dev_051"]}
TASKS={"dev_028":"object","dev_011":"spatial","dev_051":"goal"}


def supplementary_pass(workspace,release):
    base=Path(workspace)/"option1"
    if not base.is_dir() or release==PARENT:return False
    def read(p):return json.loads((base/p).read_bytes())
    try:
        prereg=read("preregistration.json")
        if prereg!={"parent":PARENT,"roster":ROSTER,"limit":6,"original_reservations":16,"formal_calls":0}:return False
        if read("verification-release.json")["release_sha"]!=release:return False
        db=sqlite3.connect((base/"reservations.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        try:actual=db.execute("select mode,slot,eid,release,status from trials order by mode,slot").fetchall()
        finally:db.close()
        expected=[(phase,i,eid,PARENT if phase=="diagnose" else release,"scored")
                  for phase,roster in ROSTER.items() for i,eid in enumerate(roster,1)]
        if actual!=expected:return False
        qualification=read("verify/summary.json")
        if (qualification["release_sha"]!=release or qualification["passed"] is not True
                or qualification["supplementary_reservations"]!=6):return False
        for phase,slot,eid,key,_ in expected:
            data=read(f"{phase}/{slot:02d}-{eid}/result.json")
            native=data["official"];process=data["process"]
            if (data["eid"]!=eid or native["episode_id"]!=eid or data["release"]!=key or data["status"]!="scored"
                    or native["split"]!="dev" or native["task_key"]!=TASKS[eid]+"_t0" or data["task"]!=TASKS[eid]
                    or data["policy_error"] or process["issues"] or process["provider_errors"]):return False
            if phase=="verify":
                standard=native["success_1_0x"] is True
                if not standard and not (eid=="dev_011" and process["prefix_by_target"].get("black bowl",0)>=4):return False
                if standard and native["success_1_5x"] is not True:return False
                row=qualification["rows"][slot-1]
                if (row["eid"]!=eid or row["standard"]!=standard or row["extended"]!=native["success_1_5x"]
                        or row["stages"]!=process["prefix_by_target"] or row["issues"]!=process["issues"]):return False
        return len(qualification["rows"])==4
    except (FileNotFoundError,KeyError,IndexError,ValueError,TypeError,sqlite3.Error):
        return False
