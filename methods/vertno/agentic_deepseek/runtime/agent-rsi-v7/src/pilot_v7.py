"""Run pre-committed development starts using the original evaluator and SQLite ledger."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap_v7 as boot

PUBLIC={"spatial":["dev_001","dev_011","dev_014"],"object":["dev_028","dev_039","dev_029"],
        "goal":["dev_051","dev_058","dev_064"],"long":["dev_086","dev_079","dev_076"]}
OLD=boot.V6/"runs/formal-v6"

def run(label, ids, source=None):
    release,common=boot.setup()
    from rsi_engine_v2 import load_legacy,run_batch
    from rsi_store_v2 import Ledger,immutable
    from evolution_v3 import load_bindings,save_bindings
    tasks,dev=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    episodes={e["episode_id"]:e for e in dev if e["split"]=="dev"}
    with closing(Ledger(OLD,readonly=True)) as old:
        prior=old.get_state()
        old_key=old.db.execute("select distinct bundle from trials where phase='baseline'").fetchone()[0]
    probes={eid for seq in prior["plan"]["probe"].values() for eid in seq}
    heldouts={t:prior["plan"]["validation"][t][:3] for t in PUBLIC}
    chosen=None
    if label=="eng-bowl":
        chosen=["dev_001"]
    elif label=="agent-public":
        chosen=sum(PUBLIC.values(),[])
    elif label.startswith("control-") and label[8:] in PUBLIC:
        chosen=heldouts[label[8:]]
    elif label[:3] in ("r01","r02","r03") and label[3:4]=="-" and label[4:] in PUBLIC:
        task=label[4:]
        chosen=PUBLIC[task]+heldouts[task]
    if chosen!=ids or not set(ids)<=episodes.keys() or len(ids)!=len(set(ids)):
        raise ValueError("Requested starts differ from the registered development cohort")
    if label.startswith("eng-") and not set(chosen)<=probes: raise ValueError("Engineering allowed only on public starts")
    if label.startswith("eng-") != (source is None): raise ValueError("Wrong policy provenance for this cohort")
    sources=load_bindings(OLD,old_key)[1] if source is None else json.loads(Path(source).read_bytes())
    study=boot.V7/"runs"/label
    study.mkdir(exist_ok=True,parents=True)
    with closing(Ledger(study)) as ledger:
        bundle=save_bindings(study,sources)
        immutable(study/"roster.json",json.dumps({"label":label,"ids":ids,"bundle":bundle},sort_keys=True).encode())
        state=ledger.get_state() or {"schema":"air5023-v3","env":{"runtime_lock":boot.runtime(release),"backend":"libero"},
            "circuit":{"blocked":False,"key":None,"consecutive":0},"rounds":[],"active":None,"frozen":None}
        state.setdefault("plan",{"probe":prior["plan"]["probe"]})
        state["circuit"].setdefault("key",None)
        state["circuit"].setdefault("consecutive",0)
        ledger.save_state(state)
        # The first engineering reservation failed in recorder setup before env.reset.
        retry=label=="eng-bowl" and ledger.count()==1 and not (study/"trials/1").exists()
        rows=run_batch(ledger,state,"baseline",ids,bundle,episodes,tasks,SimpleNamespace(mock_frames=False,retry_incomplete=retry))
        if len(rows)!=len(ids) or any(r["status"]!="scored" for r in rows): raise RuntimeError("Incomplete cohort")
        print(label, len(rows), "scored",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label");parser.add_argument("ids",nargs="+");parser.add_argument("--source")
    args=parser.parse_args();run(args.label,args.ids,args.source)
