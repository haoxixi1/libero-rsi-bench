"""Candidate generation, private promotion checks, public feedback and paired independent evaluation."""
import ast
from copy import deepcopy
import difflib
import fcntl
import inspect
from pathlib import Path
import re

from study import ROOT,V81,PLAN,TASKS,BASE,read,write,write_once,read_rows,verify_base,run_panel,digest
from packet import packet,send,compact,obs,facts
from small_rsi import reply_object,physical_calls
from policy_language import review
import policy_v2

def checked(source):
    program=review(source)
    for node in ast.walk(ast.parse(program)):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and re.search(r"\b(dev_\d+|[aw]\d+)\b",node.value):
            raise ValueError("Use observed object IDs, never hard-coded IDs")
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or not isinstance(node.func.value,ast.Name) or node.func.value.id!="skills":
            continue
        method=getattr(policy_v2.Skills,node.func.attr,None)
        if method:
            inspect.signature(method).bind(None,*[None for a in node.args],**{k.arg:None for k in node.keywords})
    return program

def static_fix(folder,source,error):
    from packet import actual_manual
    md=("\n".join(["# Static compatibility check before robot execution",
        "The program has not run. Keep all robot calls, observations, branching decisions, ordering, numeric parameters and goals. Only express the same program in accepted Python. Provide one JSON object with source containing the full corrected module. No policy redesign.",
        "Diagnostic: "+str(error),"Python contract: "+actual_manual()["python"],"Program:","\x60\x60\x60python",source,"\x60\x60\x60"]))
    reply=reply_object(send(folder/"static-repair",md,{},[]))
    revised=checked(reply["source"])
    if physical_calls(source)!=physical_calls(revised):raise ValueError("Static fix changed the substantive robot calls")
    return revised

def make_candidate(n,task,parent,places,last):
    label=f"rsi-{n:02}-{task}"
    folder=ROOT/"model"/label
    before=read(parent)
    md,images,index,_=packet(task,n,before[task]["task"],places,last)
    result=send(folder,md,images,index)
    reply=reply_object(result)
    if not isinstance(reply,dict) or not isinstance(reply.get("source"),str):raise ValueError("Missing candidate program")
    prediction={k:reply.get(k) for k in ("diagnosis","hypothesis","prediction")}
    write(folder/"prediction.json",prediction)
    try:
        program=checked(reply["source"])
    except (ValueError,SyntaxError,TypeError) as error:
        program=static_fix(folder,reply["source"],error)
    positive=deepcopy(before)
    positive[task]["task"]=program
    write(folder/"bindings.json",positive)
    return folder/"bindings.json",prediction

def training_places(task):
    t=read(ROOT/"results/training.json")[task]
    return {e:t["sources"][e] for e in t["ids"]}

def observed(places):
    return {e:facts(obs(ROOT/"runs"/folder,e)[0]) for e,folder in places.items()}

def native_counts(data):return sum(d["standard"] for d in data.values())

def stat(row):
    return {k:row[k] for k in ("standard","extended","steps","macros","last_call_step","policy_error","service_errors")}

def reflected(f):
    keys=("standard","extended","steps","macros","last_call_step","pick_calls","release_commands","positive_place_returns","drawer_close_reached","drawer_pull_segments_reached","reading_counts","last_residual","active_calls","policy_error","service_errors")
    result={k:f[k] for k in keys}
    result["confirmed"]=[(o["query"],o["step"]) for o in f["verified_products"]]
    result["newly_observed_words"]=[(x["requested"],x["visible_words"],x["step"]) for x in f["wrist_readings"] if x["visible_words"]]
    return result

def diff(a,b):
    return "".join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),"parent.py","candidate.py",n=2))

def physical_baseline_ok(rows):
    for e,r in rows.items():
        if r["service_errors"] or r["policy_error"]:raise RuntimeError("Baseline error "+e+" "+str(r["policy_error"]))

def iterate(n,task,parent,training,gate,last):
    label=f"rsi-{n:02}-{task}"
    before=observed({**training,**gate});physical_baseline_ok(before)
    folder=ROOT/"model"/label
    try:
        candidate,prediction=make_candidate(n,task,parent,training,last)
    except (ValueError,SyntaxError,TypeError,KeyError) as error:
        # Legitimately charged proposals survive across restarts. Transport failures are handled separately.
        if not (folder/"completion.json").is_file():raise
        if (folder/"static-repair/dispatched.json").is_file() and not (folder/"static-repair/completion.json").is_file():raise
        prediction=read(folder/"prediction.json") if (folder/"prediction.json").is_file() else {}
        old=read(parent)[task]["task"]
        try:raw=reply_object(read(folder/"completion.json")).get("source","")
        except (ValueError,KeyError):raw=""
        change=diff(old,raw) if isinstance(raw,str) and raw else ""
        history={"round":n,"decision":"Not adopted: candidate never ran; static validation: "+str(error),"prediction":prediction,
                 "diff":change,"training":{}}
        write(ROOT/"results"/(label+".json"),{"round":n,"task":task,"decision":"static_rejected","error":str(error),
              "promoted":False,"training":{},"gate":{},"history":history,"simulation_count":0})
        print(label,"static rejected",str(error),flush=True)
        return parent,training,gate,history,False
    ids=list(training)+list(gate)
    study=run_panel(label,ids,candidate)
    after=observed({e:study.name for e in ids})
    if any(r["service_errors"] for r in after.values()):raise RuntimeError("Service fault, inspect snapshot "+label)
    clean=all(not r["policy_error"] for r in after.values())
    loss=[e for e in ids if any(before[e][k] and not after[e][k] for k in ("standard","extended"))]
    gain=[e for e in ids if after[e]["standard"] and not before[e]["standard"]]
    approved=bool(clean and not loss and gain)
    changes={e:{"before":stat(before[e]),"after":stat(after[e])} for e in ids}
    change=diff(read(parent)[task]["task"],read(candidate)[task]["task"])
    write_once(ROOT/"results"/(label+".diff"),change.encode())
    # The public card contains only training evidence. The private selector's overall decision is public; case-level blind information is not.
    tr_loss=[e for e in training if e in loss];tr_gain=[e for e in training if e in gain]
    message=("Adopted" if approved else "Not adopted")+". Visible training results: "+str(len(tr_gain))+" new standard wins, "+str(len(tr_loss))+" cases lost a native metric. The selection rule also protects private checks; their contents are withheld."
    history={"round":n,"decision":message,"prediction":prediction,"diff":change,
             "training":{f"T{i+1}":{"before":reflected(before[e]),"after":reflected(after[e])} for i,e in enumerate(training)}}
    write(ROOT/"results"/(label+".json"),{"round":n,"task":task,"decision":"adopted" if approved else "not_adopted","promoted":approved,"prediction":prediction,
          "parent_sha256":digest(parent),"candidate_sha256":digest(candidate),"runtime_clean":clean,"native_gains":gain,"native_losses":loss,
          "training":{e:changes[e] for e in training},"gate":{e:changes[e] for e in gate},
          "history":history,"simulation_count":len(ids)})
    print(label,"training",native_counts({e:before[e] for e in training}),"->",native_counts({e:after[e] for e in training}),
          "private",native_counts({e:before[e] for e in gate}),"->",native_counts({e:after[e] for e in gate}),"promoted",approved,flush=True)
    if approved:
        return candidate,{e:label for e in training},{e:label for e in gate},history,native_counts(after)==len(ids)
    return parent,training,gate,history,False

def closure(last_cards):
    if not last_cards:return
    text=["# Read back the final measured results of your proposals",
        "This is a feedback receipt after the programs were frozen. No code, revisions or new robot actions. Report for each task what was actually improved or regressed on the four disclosed training examples and whether your prediction was supported. A physical release is not native full success. Distinguish observations from explanations. Return one JSON object keyed by task. No private gate or independent results are supplied."]
    for task,card in last_cards.items():
        text += ["## "+task,card["decision"],"Prediction: "+compact(card["prediction"])]
        for case,entry in card["training"].items():
            text += [case+" before "+compact(entry["before"]),case+" after "+compact(entry["after"])]
    result=send(ROOT/"model/outcome-readback","\n".join(text),{},[])
    write(ROOT/"results/readback.json",{"response":reply_object(result),"feedback_only":True,"updated_policy":False})

def evaluate_final(current):
    plan=read(PLAN);frozen=read(ROOT/"results/final-freeze.json")
    assert digest(current)==frozen["rsi_sha256"]
    data={}
    for task in TASKS:
        ids=plan["split"][task]["holdout"]
        baseline=run_panel("holdout-agent-"+task,ids,BASE)
        matched=task in frozen["changed"]
        after=run_panel("holdout-rsi-"+task,ids,current) if matched else baseline
        b=observed({e:baseline.name for e in ids});a=observed({e:after.name for e in ids})
        physical_baseline_ok(b)
        if any(x["service_errors"] for x in a.values()):raise RuntimeError("Holdout service fault")
        data[task]={e:{"agent":stat(b[e]),"rsi":stat(a[e]),"identical_reuse":not matched} for e in ids}
        print("holdout",task,native_counts(b),"->",native_counts(a),flush=True)
    write(ROOT/"results/holdout.json",data)
    replay={}
    old=read(V81/"results/unshown-paired.json")["cases"]
    for task in TASKS:
        ids=read(V81/"results/precommit.json")["unshown"][task]
        if task in frozen["changed"]:
            new=run_panel("replay-"+task,ids,current)
            after=observed({e:new.name for e in ids})
            if any(r["service_errors"] for r in after.values()):raise RuntimeError("Replay service fault")
        else:after=None
        replay[task]={e:{"agent":old[e]["agent"],"rsi":stat(after[e]) if after else old[e]["agent"],
                         "identical_reuse":after is None} for e in ids}
    write(ROOT/"results/replay.json",replay)

def main():
    if not (ROOT/"results/baseline-ready.json").is_file():raise RuntimeError("Waiting for screening baseline")
    verify_base();plan=read(PLAN)
    material={name:digest(ROOT/"src"/name) for name in ("study.py","packet.py","campaign.py")}
    write(ROOT/"results/initial-freeze.json",{"writer_and_protocol":material,"base_sha":digest(BASE),"roster":digest(PLAN)})
    current=ROOT/"model/agent.json"
    last_cards={}
    for i,task in enumerate(TASKS):
        tr=training_places(task);ga={e:"gate-"+task for e in plan["split"][task]["gate"]}
        if all(x["standard"] for x in observed(tr).values()):
            print("No observed failures after training-only screen",task,flush=True);continue
        last=None
        for n in (1+2*i,2+2*i):
            current,tr,ga,last,saturated=iterate(n,task,current,tr,ga,last)
            last_cards[task]=last
            if saturated:break
    final=ROOT/"model/retained-modules.json";write_once(final,current.read_bytes())
    a,r=read(BASE),read(final)
    changed=[t for t in TASKS if a[t]!=r[t]]
    assert a["object"]==r["object"] and a["spatial"]==r["spatial"]
    write(ROOT/"results/final-freeze.json",{"changed":changed,"agent_sha256":digest(BASE),"rsi_sha256":digest(final),"plan_sha256":digest(PLAN)})
    closure(last_cards)
    evaluate_final(final)
    print("Completed frozen experiment",flush=True)

if __name__=="__main__":
    with (ROOT/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
