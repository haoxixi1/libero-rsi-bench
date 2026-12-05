"""Versioned public skills, short-budget curriculum, and physically paired selection."""
import difflib
import hashlib
import json
from pathlib import Path

from policy_review_v2 import PATCH_FIELDS, TASKS, apply_edit, canonical_source, load_task, review
from rsi_store_v2 import immutable


EMPTY_HELPER = "def run(api, skills, task_meta):\n    return False\n"
COURSE = ("object","spatial","goal","long") * 2


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value,str) else value).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def normalize(reply):
    if not isinstance(reply,dict):raise ValueError("Expected one JSON object")
    if "reply" in reply:
        if set(reply)!={"type","reply"} or not isinstance(reply["type"],str) or not isinstance(reply["reply"],dict):
            raise ValueError("Ambiguous response envelope")
        reply=reply["reply"]
    if "reply" in reply:raise ValueError("Nested response envelope")
    return dict(reply)


def bind(sources):
    main=load_task(sources["task"])
    helper=load_task(sources["helper"],helper=True)
    def execute(api,skills,task_meta):
        class Interface:
            def __getattr__(self,name):
                return getattr(skills,name)
            def helper(self,action,track_id=None,container_id=None):
                if not isinstance(action,str) or len(action)>80:return False
                data=dict(task_meta,helper_action=action,helper_target=track_id,helper_destination=container_id)
                return helper(None,skills,data)
        return main(None,Interface(),task_meta)
    return execute


def save_bindings(study,sources):
    if set(sources)!=set(TASKS):raise ValueError("Four task bindings required")
    version={}
    for t in TASKS:
        pair=sources[t]
        if set(pair)!={"task","helper"}:raise ValueError("Incomplete skill binding")
        version[t]={}
        for k in ("task","helper"):
            text=review(pair[k],helper=k=="helper")
            digest=sha(text);immutable(Path(study)/"v3-objects"/(digest+".py"),text.encode())
            version[t][k]=digest
    raw=canonical({"schema":"v3-task-bindings","tasks":version}).encode()
    key=sha(raw);immutable(Path(study)/"bundles"/(key+".json"),raw)
    return key


def load_bindings(study,key):
    raw=(Path(study)/"bundles"/(key+".json")).read_bytes()
    if sha(raw)!=key:raise ValueError("Binding manifest digest mismatch")
    index=json.loads(raw)
    if index.get("schema")!="v3-task-bindings" or set(index["tasks"])!=set(TASKS):raise ValueError("Invalid binding manifest")
    sources={}
    hashes={}
    for task,pair in index["tasks"].items():
        sources[task]={}
        if set(pair)!={"task","helper"}:raise ValueError("Invalid task binding")
        for part,digest in pair.items():
            if not isinstance(digest,str) or len(digest)!=64 or any(k not in "0123456789abcdef" for k in digest):
                raise ValueError("Invalid content address")
            text=(Path(study)/"v3-objects"/(digest+".py")).read_bytes()
            if sha(text)!=digest:raise ValueError("Policy object digest mismatch")
            sources[task][part]=review(text,helper=part=="helper")
        hashes[task]=sha(canonical(pair))
    return hashes,sources


def candidate(parent,raw,task,offered=None):
    response=normalize(raw); offered=offered or {}
    note=response.pop("diagnosis",None)
    evidence=response.pop("reflection",None)
    if note is not None and not isinstance(note,str):raise ValueError("Diagnosis must be text")
    if evidence is not None and not isinstance(evidence,dict):raise ValueError("Reflection must be a JSON object")
    helper_edit=response.pop("helper",None)
    if set(response)!=PATCH_FIELDS:raise ValueError("Missing or unexpected task edit fields")
    if response["parent_sha256"]!=sha(parent["task"]) or response["task"]!=task or task not in TASKS:
        raise ValueError("Task or true parent hash mismatch")
    if not isinstance(response["hypothesis"],str) or not response["hypothesis"].strip() or response["expected_stage"] not in ("S1","S2","S3","S4","S5"):
        raise ValueError("Missing hypothesis or stage")
    new=dict(parent)
    diff=""
    if response["edits"]!=[]:
        new["task"],diff=apply_edit(parent["task"],response,task)
    if helper_edit is not None:
        if not isinstance(helper_edit,dict):raise ValueError("Invalid helper change")
        if set(helper_edit)=={"use_sha256"} and helper_edit["use_sha256"] in offered:
            new["helper"]=offered[helper_edit["use_sha256"]]
            if sha(new["helper"])!=helper_edit["use_sha256"]:raise ValueError("Shared helper hash mismatch")
        elif set(helper_edit)=={"base_sha256","source"} and helper_edit["base_sha256"]==sha(parent["helper"]):
            new["helper"]=review(canonical_source(helper_edit["source"]),helper=True)
        else:raise ValueError("Unknown or unverified helper version")
        hd=list(difflib.unified_diff(parent["helper"].splitlines(True),new["helper"].splitlines(True),
                                     fromfile="a/helper_skills.py",tofile="b/helper_skills.py"))
        if sum(l[0] in "+-" for l in hd[2:])>64:raise ValueError("Helper edit exceeds 64 added/removed lines")
        diff+="".join(hd)
    if new==parent:raise ValueError("No executable change")
    return new,diff,{"diagnosis":note,"reflection":evidence}


def choose_task(rounds,public_rows):
    index=len(rounds)
    if index>=10:return None
    if index<len(COURSE):return COURSE[index]
    counts={t:sum(r["task"]==t for r in rounds) for t in TASKS}
    def key(task):
        rows=public_rows.get(task,[])
        def stage(row):
            return max(row["result"]["process"]["prefix_by_target"].values(),default=0)
        near=sum(stage(x) in (3,4) and not x["result"]["official"]["success_1_0x"] for x in rows)
        advanced_helper=task=="long" and any(r.get("helper_available") and r["task"]=="object" for r in rounds)
        return near, bool(advanced_helper), -COURSE.index(task)
    eligible=[t for t in COURSE[:4] if counts[t]<3]
    return max(eligible,key=key)


def performance(rows):
    return {r["eid"]:(bool(r["result"]["official"]["success_1_0x"]),
            tuple(sum(int(k)>=s for k in r["result"]["process"]["prefix_by_target"].values()) for s in (5,4,3)))
            for r in rows if r["status"]=="scored"}


def paired(before,after,count):
    a,b=performance(before),performance(after)
    if len(a)!=count or set(a)!=set(b) or len(before)!=count or len(after)!=count:
        raise ValueError("Need complete matched starts")
    ids=sorted(a)
    gained=sum(b[k][0] and not a[k][0] for k in ids)
    lost=sum(a[k][0] and not b[k][0] for k in ids)
    stages=[]
    for i in range(3):
        up=sum(b[k][1][i]>a[k][1][i] for k in ids);down=sum(b[k][1][i]<a[k][1][i] for k in ids)
        stages.append({"stage":5-i,"up":up,"down":down,"net":up-down})
    return {"starts":count,"official_gained":gained,"official_lost":lost,"stages":stages}


def compare(public_old,public_new,blind_old,blind_new):
    p=paired(public_old,public_new,8);v=paired(blind_old,blind_new,16)
    defective=any(r["result"].get("policy_error") or r["result"]["process"].get("issues") or
                  r["result"]["process"].get("provider_errors") for r in public_new+blind_new)
    clean=not defective and v["official_lost"]==0 and p["official_lost"]==0
    promoted=clean and v["official_gained"]>0
    level=None
    if clean and not promoted:
        for i,c in enumerate(v["stages"]):
            if not c["up"] and not c["down"]:continue
            level=c["stage"]
            promoted=c["net"]>=2 and p["stages"][i]["net"]>0 and all(p["stages"][j]["net"]>=0 and v["stages"][j]["down"]==0 for j in range(i))
            break
    high=next((i for i,z in enumerate(p["stages"]) if z["net"]!=0),None)
    retain=clean and (promoted or (high is not None and p["stages"][high]["net"]>0 and all(z["net"]>=0 for z in v["stages"][:high+1])))
    return {"public":p,"validation_aggregate_only":v,"safety_or_execution_problem":defective,
            "deciding_physical_level":level,"promoted":promoted,"retained":retain}
