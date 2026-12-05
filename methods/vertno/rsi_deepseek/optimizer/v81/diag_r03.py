"""Isolated six-start compiler-equivalence diagnosis. Its outcomes cannot change the official policies."""
import ast
from copy import deepcopy
from hashlib import sha256
import sys
from study import ROOT,PLAN,read,write,write_once,digest,run_panel
from small_rsi import physical_calls,reply_object
from policy_language import review
from packet import obs,facts

LABEL="diagnostic-r03-goal"

def commit():
    target=ROOT/"model"/LABEL
    record=read(ROOT/"model/rsi-03-goal/completion.json")
    raw=reply_object(record)["source"]
    prefix="import math\n"
    if not raw.startswith(prefix):raise ValueError("Expected the original one-line math import")
    source=raw[len(prefix):]
    old,new=ast.parse(raw),ast.parse(source)
    assert isinstance(old.body[0],ast.Import) and old.body[0].names[0].name=="math" and len(old.body[0].names)==1
    old.body.pop(0)
    assert ast.dump(old)==ast.dump(new)
    assert physical_calls(raw)==physical_calls(source)
    checked=review(source)
    prior=read(ROOT/"model/agent.json");bundle=deepcopy(prior);bundle["goal"]["task"]=checked
    write(target/"bindings.json",bundle)
    ids=read(ROOT/"results/training.json")["goal"]["ids"]+read(PLAN)["split"]["goal"]["gate"]
    spec={"original_bytes_sha256":sha256(raw.encode()).hexdigest(),"normalized_source_sha256":sha256(checked.encode()).hexdigest(),
          "bindings_sha256":digest(target/"bindings.json"),"ids":ids,"robot_call_ast_equal":True,"entire_remaining_ast_equal":True,
          "removed":"import math","module":"goal","model_calls":0,"diagnostic_only":True,"changes_formal_decision":False,
          "protocol":"Commit the single-line removal and hashes before any diagnostic simulation. After all primary and historical evaluations run this one original candidate on six registered starts. Never feed to policy writer, never select on it."}
    write(ROOT/"results/diagnostic-precommit.json",spec)
    return target/"bindings.json",ids

def run():
    source,ids=commit()
    if not (ROOT/"results/replay.json").is_file():raise RuntimeError("Formal evaluation must finish first")
    final=ROOT/"results/final-freeze.json";p=digest(final)
    data=run_panel(LABEL,ids,source);train=read(ROOT/"results/training.json")["goal"]["sources"]
    memo={}
    for e in ids:
        baseline=ROOT/"runs"/(train[e] if e in train else "gate-goal")
        before=facts(obs(baseline,e)[0]);after=facts(obs(data,e)[0])
        fields=("standard","extended","steps","macros","drawer_close_reached","drawer_pull_segments_reached","last_residual","active_calls","policy_error","service_errors")
        memo[e]={"before":{k:before[k] for k in fields},"after":{k:after[k] for k in fields}}
        if after["service_errors"]:raise RuntimeError("Diagnostic service error")
    assert digest(final)==p
    write(ROOT/"results/diagnostic-r03-goal.json",{"formal":False,"changed_any_frozen_policy":False,"model_calls":0,"cases":memo})
    print("R03 isolated six-case diagnosis",[(e,int(v["before"]["standard"]),int(v["after"]["standard"])) for e,v in memo.items()],flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--commit"]:commit()
    else:run()
