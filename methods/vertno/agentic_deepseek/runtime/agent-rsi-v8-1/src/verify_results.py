"""Audit completed rosters, native results, policy provenance and physical run counts."""
import json
import sqlite3
from hashlib import sha256
from datetime import datetime
from run_v8 import ROOT,setup


def read(path):return json.loads(path.read_bytes())


def verify():
    _,common=setup()
    from model_v7 import write
    from rsi_engine_v2 import load_legacy
    from compare import execution
    from audit_v7 import read_rows
    plan=read(ROOT/"results/precommit.json")
    paired=read(ROOT/"results/public-paired.json")
    held=read(ROOT/"results/unshown-paired.json")
    frozen=read(ROOT/"results/frozen-final.json")
    old_root=ROOT.parent/"agent-rsi-v8"
    parent=read(ROOT/"model/agent.json");retained=read(ROOT/"model/retained-modules.json")
    prev=read(old_root/"results/matched-public.json")["cases"]
    _,spec=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    dev={r["episode_id"]:r for r in spec if r["split"]=="dev"}
    records={}
    runtime={}
    consumed=0
    for path in sorted((ROOT/"runs").glob("*/campaign.sqlite")):
        folder=path.parent
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
            rows=db.execute("select eid,status,result,started,ended from trials order by id").fetchall()
        roster=read(folder/"roster.json")["ids"]
        if [r[0] for r in rows]!=roster or any(r[1]!="scored" for r in rows):raise ValueError(folder.name+" incomplete")
        assert set(roster)<=dev.keys()
        native={}
        for eid,_,res,_,_ in rows:
            result=json.loads(res)
            o=result["official"]
            native[eid]={"standard":o["success_1_0x"],"extended":o["success_1_5x"],"steps":o["steps_taken"],"macros":o["macro_turns"]}
            assert o["macro_turns"]<=(25 if dev[eid]["task_key"]=="long_t0" else 15)
        records[folder.name]=native
        consumed+=len(rows)
        runtime[folder.name]={"from":rows[0][3],"to":rows[-1][4],"episodes":len(rows),
           "window_seconds":(datetime.fromisoformat(rows[-1][4])-datetime.fromisoformat(rows[0][3])).total_seconds()}
    by_task={}
    failures={}
    for group,table in (("public",paired),("unshown",held)):
        cases=table["cases"]
        ids=sum(plan[group].values(),[])
        assert set(ids)==set(cases) and len(ids)==len(set(ids))
        by_task[group]={}
        for task,roster in plan[group].items():
            data=[cases[e] for e in roster]
            by_task[group][task]={"n":len(data),"agent":sum(x["agent"]["standard"] for x in data),
                    "rsi":sum(x["rsi"]["standard"] for x in data),"agent_extended":sum(x["agent"]["extended"] for x in data),
                    "rsi_extended":sum(x["rsi"]["extended"] for x in data),
                    "gained":[e for e in roster if not cases[e]["agent"]["standard"] and cases[e]["rsi"]["standard"]],
                    "lost":[e for e in roster if cases[e]["agent"]["standard"] and not cases[e]["rsi"]["standard"]]}
            for e in roster:
                assert cases[e]["task"]==task
                if group=="public":
                    assert cases[e]["agent"]["standard"]==records["agent"][e]["standard"]
                    cases[e]["v8_agent"]={k:prev[e]["v8"][k] for k in ("standard","extended","steps","macros")}
                else:
                    reuse=cases[e]["same_module_reused"]
                    assert reuse==(parent[task]==retained[task])
                    assert cases[e]["agent"]["standard"]==records["unshown-agent"][e]["standard"]
                    if reuse:assert cases[e]["rsi"]==cases[e]["agent"]
                    else:assert cases[e]["rsi"]["standard"]==records["unshown-rsi"][e]["standard"]
                cases[e]["init_state_id"]=dev[e]["init_state_id"]
        by_task[group]["all"]={k:sum(x[k] for x in by_task[group].values()) for k in ("n","agent","rsi","agent_extended","rsi_extended")}
    for study,data in records.items():
        failed=[eid for eid,value in data.items() if not value["standard"]]
        if failed:
            folder=ROOT/"runs"/study
            obs=execution(folder,read_rows(folder,failed))
            failures[study]={e:{"macros":r["macros"],"steps":r["steps"],"policy_error":r["policy_error"],
                "provider_errors":r["provider_errors"],"products":r["identified_packages"],"calls":r["tool_calls"],
                "motion":r["command_trace"],"grips":r["grips"]} for e,r in obs.items()}
    assert not set(paired["cases"]).intersection(held["cases"])
    for t in plan["public"]:
        known={dev[e]["init_state_id"] for e in plan["public"][t]}
        unseen={dev[e]["init_state_id"] for e in plan["unshown"][t]}
        if len(known)!=3 or len(unseen)!=4 or not known.isdisjoint(unseen):
            raise ValueError("Initial-state indices overlap within task "+t)
    assert sorted(t for t in parent if parent[t]!=retained[t])==sorted(frozen["changed"])
    assert held["additional_candidate_runs"]==4*len(frozen["changed"])
    receipts=[]
    for p in sorted((ROOT/"model").rglob("completion.json")):
        d=read(p);req=read(p.parent/"request.json")
        receipts.append({"name":str(p.parent.relative_to(ROOT/"model")),"family":d["advertised_family"]["family"],
                 "effort":"high","tokens":d["usage"],"finish_reason":d["finish_reason"],"completed":d["completed"],
                 "sent_images":len(req["images"])})
    for f,h in read(ROOT/"results/frozen-v81.json")["files"].items():assert sha256((ROOT/"src"/f).read_bytes()).hexdigest()==h
    report={"development_only":True,"public":paired,"unshown":held,"by_task":by_task,"simulations":consumed,
            "runtime":runtime,"model_calls":receipts,"frozen_final":frozen,
            "excluded_starts":len(set().union(*(set(x["excluded"]) for x in plan["previous_exposure_exclusions"]))),
            "prompt_files_reviewed":sum(len(x["prompt_files"]) for x in plan["previous_exposure_exclusions"])}
    write(ROOT/"results/summary.json",report)
    write(ROOT/"results/failure-details.json",failures)
    print("completed",consumed,"simulations",by_task,flush=True)


if __name__=="__main__":
    verify()
