"""Three paired public starts per candidate. The third is scored but kept out of the model packet."""
import argparse
import ast
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from run_v8 import ROOT, OLD, setup
from model import complete, manual
from compare import execution, selected


def targets():
    from pilot_v7 import PUBLIC
    return {**PUBLIC, "long": [PUBLIC["long"][1], PUBLIC["long"][0], PUBLIC["long"][2]]}


def earlier(n,task):
    history=[]
    for f in sorted((ROOT/"results").glob("rsi-??.json")):
        row=json.loads(f.read_bytes())
        if row["round"]<n and row["task"]==task:history.append(row)
    return history


def parent(n,task):
    keep=[r for r in earlier(n,task) if r["promoted"]]
    if keep:
        lab=keep[-1]["label"]
        return ROOT/"model"/lab/"bindings.json",ROOT/"runs"/lab
    return ROOT/"model/agent.json",ROOT/"runs/agent"


def reply_object(result):
    if result["finish_reason"]!="stop":
        raise ValueError("Incomplete answer")
    reply,end=json.JSONDecoder().raw_decode(result["text"].lstrip())
    suffix=result["text"].lstrip()[end:].strip()
    if suffix and suffix!="</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>":
        raise ValueError("Unrecognised response trailer")
    return reply


def physical_calls(source):
    return sorted(ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(source))
                  if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                  and isinstance(n.func.value,ast.Name) and n.func.value.id=="skills")


def static_repair(folder,reply,error):
    from policy_language import BUILTINS,DATA_METHODS,MATH,NODES,PUBLIC,review
    from model_v7 import write
    original=reply["source"]
    causes={str(error)}
    tree=ast.parse(original)
    functions={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    for n in ast.walk(tree):
        if isinstance(n,ast.Attribute) and n.attr not in MATH|PUBLIC|DATA_METHODS.keys():
            causes.add("unavailable method ."+n.attr)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id not in functions|BUILTINS.keys():
            causes.add("unavailable function "+n.func.id)
        if not isinstance(n,NODES):
            causes.add("unavailable syntax "+type(n).__name__)
    repair={"purpose":"Pre-execution static compatibility correction. This candidate has never run. "
                    "Make narrowly scoped edits to express the same policy with the supported Python. "
                    "Keep all robot calls, observations, selection decisions, fallback order, numeric budgets and hypothesis. "
                    "If sorting is needed use the public sorted builtin; strings in identity fields use the documented lowercase canonical names. "
                    "Return exactly one JSON object with edits, a list of {old,new}; each old must occur just once in the original module.",
            "issues":sorted(causes),"source":original,"hypothesis":reply["hypothesis"],"python":manual()["python"]}
    corrected=reply_object(complete(folder/"static-repair",repair))
    edits=corrected["edits"]
    if not isinstance(edits,list) or not 1<=len(edits)<=16:
        raise ValueError("Expected bounded static corrections")
    src=original
    for edit in edits:
        old,new=edit["old"],edit["new"]
        if not isinstance(old,str) or not old or not isinstance(new,str) or original.count(old)!=1 or src.count(old)!=1:
            raise ValueError("Static edit does not match the original source uniquely")
        src=src.replace(old,new,1)
    src=review(src)
    if physical_calls(src)!=physical_calls(original):
        raise ValueError("Static correction changed a robot call")
    write(folder/"static-repair-audit.json",{"issues":sorted(causes),"edits":edits,"robot_calls_preserved":True,
                                             "source_before":sha256(original.encode()).hexdigest(),"source_after":sha256(src.encode()).hexdigest()})
    return src


def brief(folder,ids):
    from audit_v7 import read_rows
    from archive_public import upright
    from cloud_v6 import write_once
    raw=read_rows(folder,ids)
    info=execution(folder,raw)
    cases=[];images={};index=[]
    for number,eid in enumerate(ids,1):
        slot=f"example-{number}"
        reference,row,events=raw[eid]
        record=info[eid]
        last=record["tool_calls"]
        cases.append({"example":slot,"official_standard":record["standard"],"official_extended":record["extended"],
                      "macro_cost":record["macros"],"official_success_step":record["official_success_step"],
                      "calls":last,"readable_product_evidence":record["identified_packages"],
                      "grips":record["grips"],"mechanical_commands":record["command_trace"]})
        # Store the actual time of the available image. Never describe a near-terminal photograph as an initial view.
        frames=[f for f in row.get("frames",{}).values() if f and
                all(c in f.get("views",{}) for c in ("agentview","wrist"))]
        if not frames:continue
        frame=max(frames,key=lambda f:f["step"])
        for cam in ("agentview","wrist"):
            bits=(folder/frame["views"][cam]).read_bytes()
            processed,rgb,(w,h)=upright(bits,frame["artifact_sha256"][cam+".png"])
            name=f"{slot}-{cam}.png"
            images[name]=processed
            index.append({"file":name,"sha256":sha256(processed).hexdigest(),"rgb_sha256":rgb,"height":h,"width":w,
                          "origins":[{"policy":"parent","slot":slot,"step":frame["step"],"camera":cam}]})
    return cases,images,index


def prepare(n,task,label):
    setup()
    from model_v7 import write
    from cloud_v6 import write_once
    from policy_language import review
    source,prior=parent(n,task)
    original=json.loads(source.read_bytes())
    p=original[task]["task"];h=sha256(p.encode()).hexdigest()
    cases,images,index=brief(prior,targets()[task][:2])
    folder=ROOT/"model"/label
    previous=[{"hypothesis":r["hypothesis"],"seen_examples":r["public_feedback"]}
              for r in earlier(n,task)]
    body={"purpose":"Independently improve one public robot task program. Change the program according to your diagnosis, using evidence from the two examples. "
          "Retain generality; no case IDs, frozen geometry, reference solutions or external data inside the program.",
          "task":task,"parent_sha256":h,"parent_program":p,"feedback":cases,"history":previous,
          "evidence_units":"World positions are metres. position_error_mm and jaw_opening_mm are millimetres; rotation_error_rad is radians. "
          "A motion_residual records a specific subphase before later recovery. Inspect the chronological commands and which stages actually ran. "
          "The native checker can stop an active skill before return. Its saved entry arguments still describe the command. A successful tool return can coexist with task failure. "
          "A null verified_product or missing surface is unknown; the category score and named identity are separate observations.",
          "tool_manual":manual(),"attachment_index":index,
          "output":"Return exactly one JSON object with hypothesis (testable prediction) and source (complete Python module with run(api, skills, task_meta))."}
    for name,bits in images.items():write_once(folder/"images"/name,bits)
    result=complete(folder,body,images,index)
    reply=reply_object(result)
    if set(reply)!={"source","hypothesis"} or not isinstance(reply["hypothesis"],str):
        raise ValueError("Unexpected output contract")
    new=deepcopy(original)
    try:
        compiled=review(reply["source"])
    except ValueError as error:
        compiled=static_repair(folder,reply,error)
    new[task]["task"]=compiled
    write(folder/"bindings.json",new)
    write(folder/"hypothesis.json",{"parent_sha256":h,"hypothesis":reply["hypothesis"]})
    return folder/"bindings.json"


def evaluate(n,task,label,source,*,diagnostic=False):
    release,common=setup()
    from rsi_engine_v2 import load_legacy,run_batch
    from rsi_store_v2 import Ledger
    from evolution_v3 import save_bindings
    from pilot_v7 import OLD as plan_source
    from audit_v7 import read_rows
    from model_v7 import write
    prior_source,prior=parent(n,task);ids=targets()[task]
    tasks,rows=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    eps={e["episode_id"]:e for e in rows if e["split"]=="dev"}
    with closing(Ledger(plan_source,readonly=True)) as db:probe=db.get_state()["plan"]["probe"]
    if not set(ids)<=set(probe[task]) or len(ids)!=3:raise ValueError("Expected three public development starts")
    folder=ROOT/"runs"/label;folder.mkdir(parents=True,exist_ok=True)
    write(folder/"roster.json",{"ids":ids,"seen":ids[:2],"unshown":ids[2:],"parent":sha256(prior_source.read_bytes()).hexdigest()})
    with closing(Ledger(folder)) as db:
        bundle=save_bindings(folder,json.loads(source.read_bytes()))
        state=db.get_state() or {"schema":"air5023-v3","env":{"runtime_lock":__import__("bootstrap_v7").runtime(release),"backend":"libero"},
              "plan":{"probe":probe},"circuit":{"blocked":False,"key":None,"consecutive":0},"rounds":[],"active":None,"frozen":None}
        db.save_state(state)
        samples=run_batch(db,state,"baseline",ids,bundle,eps,tasks,SimpleNamespace(mock_frames=False,retry_incomplete=False))
        if len(samples)!=3 or any(x["status"]!="scored" for x in samples):raise RuntimeError("Incomplete matched candidate")
    before=execution(prior,read_rows(prior,ids));after=execution(folder,read_rows(folder,ids))
    healthy=not any(a["policy_error"] or a["provider_errors"] for a in after.values())
    noninferior=all(after[e][k]>=before[e][k] for e in ids for k in ("standard","extended"))
    gain=any(after[e]["standard"]>before[e]["standard"] for e in ids)
    metric="standard extended steps macros official_success_step"
    changes=[{"before":selected(before[e],metric),"after":selected(after[e],metric)} for e in ids]
    hypothesis=json.loads((source.parent/"hypothesis.json").read_bytes())["hypothesis"]
    data={"round":n,"label":label,"task":task,"hypothesis":hypothesis,"promoted":bool(not diagnostic and healthy and noninferior and gain),
          "diagnostic_only":diagnostic,
          "healthy":healthy,"public_feedback":changes[:2],"not_shown_to_model":changes[2:],
          "by_start":dict(zip(ids,changes)),"candidate_evidence":after,"source_sha256":sha256(source.read_bytes()).hexdigest()}
    name=label if diagnostic else f"rsi-{n:02}"
    write(ROOT/"results"/(name+".json"),data)
    print(n,task,"promoted",data["promoted"],"paired",[(int(a["before"]["standard"]),int(a["after"]["standard"])) for a in changes],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("round",type=int,choices=(1,2,3));p.add_argument("task",choices=("object","spatial","goal","long"))
    args=p.parse_args();lab=f"rsi-{args.round:02}-{args.task}"
    evaluate(args.round,args.task,lab,prepare(args.round,args.task,lab))
