"""Carry the precommitted V8.1 development comparison through frozen, paired holdout scores."""
import difflib
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from run_v8 import ROOT,run,setup


def read(path):
    return json.loads(path.read_bytes())


def results(study,ids):
    from audit_v7 import read_rows
    from compare import execution
    return execution(study,read_rows(study,ids))


def metrics(row):
    return {key:row[key] for key in ("standard","extended","steps","official_success_step","macros","policy_error","provider_errors")}


def save_rejection(n,task,label,error):
    from model_v7 import write
    from small_rsi import reply_object
    folder=ROOT/"model"/label
    primary=folder/"completion.json"
    if not primary.is_file():raise error
    if (folder/"static-repair/dispatched.json").exists() and not (folder/"static-repair/completion.json").is_file():raise error
    try:
        hypothesis=reply_object(read(primary)).get("hypothesis","")
    except (ValueError,AttributeError):
        hypothesis=""
    write(ROOT/"results"/f"rsi-{n:02}.json",{"round":n,"task":task,"label":label,"status":"static_rejected",
          "hypothesis":hypothesis,"promoted":False,"healthy":False,"public_feedback":[],"by_start":{},
          "executed_episodes":0,"error":str(error)})


def campaign():
    setup()
    from model_v7 import write
    from cloud_v6 import write_once
    from small_rsi import prepare,evaluate,targets
    plan=read(ROOT/"results/precommit.json")
    frozen=read(ROOT/"results/frozen-v81.json")
    for name,expected in frozen["files"].items():
        if sha256((ROOT/"src"/name).read_bytes()).hexdigest()!=expected:raise RuntimeError("Changed frozen file "+name)
    if sha256((ROOT/"results/precommit.json").read_bytes()).hexdigest()!=frozen["roster"]:raise RuntimeError("Changed roster")
    public=targets()
    if public!=plan["public"]:raise ValueError("Changed public panel")
    base=read(ROOT/"model/agent.json")
    retained=base.copy()
    first=results(ROOT/"runs/agent",sum(public.values(),[]))
    current={eid:metrics(row) for eid,row in first.items()}
    rounds=[]
    for n in range(1,plan["maximum_rounds"]+1):
        incomplete=[t for t in plan["priority"] if any(not current[e]["standard"] for e in public[t])]
        if not incomplete:break
        task=min(incomplete,key=lambda t:sum(r["task"]==t for r in rounds))
        label=f"rsi-{n:02}-{task}"
        snapshot=ROOT/"results"/f"rsi-{n:02}.json"
        if not snapshot.is_file():
            print("Generating round",n,task,flush=True)
            try:
                source=prepare(n,task,label)
            except (ValueError,SyntaxError,TypeError,KeyError) as error:
                save_rejection(n,task,label,error)
            else:
                evaluate(n,task,label,source)
        r=read(snapshot)
        if r["label"]!=label:raise RuntimeError("Round scheduling mismatch")
        if (ROOT/"model"/label/"bindings.json").exists():
            candidate=read(ROOT/"model"/label/"bindings.json")[task]
            diff="".join(difflib.unified_diff(retained[task]["task"].splitlines(True),candidate["task"].splitlines(True),
                       fromfile="parent/"+task+".py",tofile=label+"/"+task+".py"))
            write_once(ROOT/"results"/(label+".diff"),diff.encode())
        if r["promoted"]:
            retained[task]=candidate
            for e in public[task]:current[e]=metrics(r["candidate_evidence"][e])
        rounds.append({k:r.get(k) for k in ("round","label","task","hypothesis","healthy","promoted","error","public_feedback","by_start")})
        print("Snapshot",label,"promoted",r["promoted"],flush=True)
    final_source=ROOT/"model/retained-modules.json"
    write(final_source,retained)
    changed=[t for t in public if base[t]!=retained[t]]
    write(ROOT/"results/public-paired.json",{"rounds":rounds,"changed":changed,
          "cases":{e:{"task":t,"agent":metrics(first[e]),"rsi":current[e]} for t in public for e in public[t]}})
    write(ROOT/"results/frozen-final.json",{"changed":changed,"agent_sha256":sha256((ROOT/"model/agent.json").read_bytes()).hexdigest(),
          "retained_sha256":sha256(final_source.read_bytes()).hexdigest(),"split":"development","roster_sha256":frozen["roster"]})
    # No holdout outcome is inspected until both final policies are frozen.
    fresh=plan["unshown"]
    ids=[e for i in range(4) for t in ("spatial","object","goal","long") for e in [fresh[t][i]]]
    run("unshown-agent",ids,ROOT/"model/agent.json")
    before=results(ROOT/"runs/unshown-agent",ids)
    replay=[e for e in ids if any(e in fresh[t] for t in changed)]
    after={}
    if replay:
        run("unshown-rsi",replay,final_source)
        after=results(ROOT/"runs/unshown-rsi",replay)
    paired={}
    for task,roster in fresh.items():
        for e in roster:
            paired[e]={"task":task,"agent":metrics(before[e]),"rsi":metrics(after.get(e,before[e])),
                       "same_module_reused":e not in after}
    write(ROOT/"results/unshown-paired.json",{"cases":paired,"unique_ids":len(ids),"additional_candidate_runs":len(replay)})
    print("Final paired holdout",sum(x["agent"]["standard"] for x in paired.values()),
          sum(x["rsi"]["standard"] for x in paired.values()),"/",len(paired),flush=True)


if __name__=="__main__":
    with (ROOT/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        campaign()
