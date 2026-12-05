"""Isolated V8 public engineering panel, using the original course simulation and scorer."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/"agent-rsi-v7"
sys.path.insert(0,str(OLD/"src"))
import bootstrap_v7 as boot


def setup():
    release,common=boot.setup()
    from capture_repair import install
    install()
    sys.path.insert(0,str(HERE))
    import policy_v2, skill_interface, evolution_v3
    from feedback import install as measured_receipts
    measured_receipts()
    from robot import Robot
    import policy_language as lang
    if not issubclass(policy_v2.Skills,Robot):
        policy_v2.Skills=type("V8SimulatorSkills",(Robot,policy_v2.Skills),{})
        skill_interface.PUBLIC_OPERATIONS=tuple(sorted(set(skill_interface.PUBLIC_OPERATIONS)|lang.PUBLIC))
        evolution_v3.review, evolution_v3.load_task = lang.review,lang.load
    return release,common


def run(label, ids=None, source=None):
    release,common=setup()
    from pilot_v7 import PUBLIC, OLD as prior_ledger
    from model_v7 import write
    from rsi_store_v2 import Ledger
    from rsi_engine_v2 import load_legacy,run_batch
    from evolution_v3 import save_bindings
    from audit_v7 import read_rows,measure
    if label in ("drawer-check-a","drawer-check-b"):
        ids=ids or ["dev_058"]
        if len(ids)!=1 or ids[0] not in ("dev_058","dev_064"):raise ValueError("Unregistered engineering start")
        source=ROOT.parent/"agent-rsi-v8/model/agent.json"
    elif label=="agent":
        ids=[PUBLIC[t][i] for i in range(3) for t in ("spatial","object","goal","long")]
        source=ROOT/"model/agent.json"
    elif label in ("unshown-agent","unshown-rsi"):
        plan=json.loads((ROOT/"results/precommit.json").read_bytes())
        expected=sum(plan["unshown"].values(),[])
        if not ids or not set(ids)<=set(expected) or len(ids)!=len(set(ids)):raise ValueError("Unexpected holdout group")
        if label=="unshown-agent" and set(ids)!=set(expected):raise ValueError("Baseline must cover every held-out start")
    else:raise ValueError("Unknown evaluation panel")
    folder=ROOT/"runs"/label
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/"roster.json",{"purpose":label,"ids":ids,"source_sha256":sha256(source.read_bytes()).hexdigest(),
                                "runtime_files":{p.name:sha256(p.read_bytes()).hexdigest() for p in (HERE/"robot.py",HERE/"scene.py",HERE/"policy_language.py",HERE/"run_v8.py")}})
    tasks,all_eps=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    eps={row["episode_id"]:row for row in all_eps if row["split"]=="dev"}
    with closing(Ledger(prior_ledger,readonly=True)) as db: probe=db.get_state()["plan"]["probe"]
    if not set(ids)<=eps.keys() or (not label.startswith("unshown-") and not set(ids)<=set(sum(probe.values(),[]))):
        raise ValueError("Development cohort mismatch")
    with closing(Ledger(folder)) as ledger:
        bundle=save_bindings(folder,json.loads(source.read_bytes()))
        state=ledger.get_state() or {"schema":"air5023-v3","env":{"runtime_lock":boot.runtime(release),"backend":"libero"},
              "plan":{"probe":probe},"circuit":{"blocked":False,"key":None,"consecutive":0},"rounds":[],"frozen":None,"active":None}
        ledger.save_state(state)
        out=run_batch(ledger,state,"baseline",ids,bundle,eps,tasks,SimpleNamespace(mock_frames=False,retry_incomplete=False))
        if len(out)!=len(ids) or any(row["status"]!="scored" for row in out):
            raise RuntimeError("Incomplete scored panel: inspect the public trial ledger")
    scores={}
    for eid,(p,meta,events) in read_rows(folder,ids).items():
        val=measure(meta,events)
        val["commands"]=[{k:v for k,v in e.items() if k in ("step","kind","phase","macro_number","gripper","goal_xyz",
                        "container_id","container_xy","anchor_step","source","before_xyz","after_xyz","result","reason")}
                         for e in events if e["kind"] in ("v8_command","v8_grip","v8_landing","v8_action")]
        val["wall_seconds"]=meta.get("wall_sec")
        val["provider_errors"]=meta.get("process",{}).get("provider_errors",[])
        scores[eid]=val
    write(ROOT/"results"/(label+".json"),scores)
    print(label,len(scores),"scored",sum(v["standard"] for v in scores.values()),"standard",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label",choices=["drawer-check-a","drawer-check-b","agent"])
    parser.add_argument("--id")
    args=parser.parse_args()
    run(args.label, [args.id] if args.id else None)
