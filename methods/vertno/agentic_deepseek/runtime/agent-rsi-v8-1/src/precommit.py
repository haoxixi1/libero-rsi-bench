"""Commit dev-only rosters using earlier evidence inventories, without consulting held-out scores."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import re

from run_v8 import ROOT,setup

SALT="AIR5023-V8.1-heldout-dev-20261203"
HISTORY=("agent-rsi","agent-rsi-v2","agent-rsi-v3","agent-rsi-v5","agent-rsi-v6",
         "agent-rsi-v6-1","agent-rsi-v6-2","agent-rsi-v7","agent-rsi-v7-1","agent-rsi-v8")


def commit():
    _,common=setup()
    from small_rsi import targets
    from rsi_store_v2 import Ledger
    from rsi_engine_v2 import load_legacy
    from model_v7 import write
    _,rows=load_legacy(common/"tools/agent_rsi").read_protocol(common/"sources/libero-rsi-bench")
    pools={t:[] for t in targets()}
    for row in rows:
        if row["split"]=="dev":pools[row["task_key"].removesuffix("_t0")].append(row["episode_id"])
    excluded=set(sum(targets().values(),[]))
    inventory=[]
    for version in HISTORY:
        root=ROOT.parent/version
        history_ids=set()
        files={}
        for source in (root/"runs",root/"formal",root/"model"):
            if not source.is_dir():continue
            for path in sorted(source.rglob("prompt.*")):
                if path.suffix not in (".json",".txt") or not path.is_file():continue
                if any("sealed" in part or part in ("test_id","test_ood") for part in path.parts):continue
                data=path.read_bytes()
                history_ids.update(s.decode() for s in re.findall(rb"\bdev_\d{3}\b",data))
                files[str(path.relative_to(root))]=sha256(data).hexdigest()
        # V2–V6 hide IDs in model input. Their eight per-task public probe slots are the source pool.
        for db in sorted((root/"runs").glob("formal*/campaign.sqlite")):
            with closing(Ledger(db.parent,readonly=True)) as ledger:
                state=ledger.get_state() or {}
                for group in state.get("plan",{}).get("probe",{}).values():history_ids.update(group)
        # Include even earlier V7 validation controls conservatively; in V8, all runs used public starts.
        if version in ("agent-rsi-v7","agent-rsi-v7-1","agent-rsi-v8"):
            for path in sorted((root/"runs").glob("*/roster.json")):
                data=path.read_bytes()
                history_ids.update(s.decode() for s in re.findall(rb"\bdev_\d{3}\b",data))
        inventory.append({"version":version,"prompt_files":files,"excluded":sorted(history_ids)})
        excluded.update(history_ids)
    unshown={}
    for task,pool in pools.items():
        available=sorted(set(pool)-excluded,key=lambda e:sha256((SALT+"/"+task+"/"+e).encode()).hexdigest())
        if len(available)<4:raise ValueError("Insufficient documented unexposed starts for "+task)
        unshown[task]=available[:4]
    record={"schema":"V8.1-selected","salt":SALT,"ranking":"ascending SHA-256 of salt/task/episode_id",
            "public":targets(),"unshown":unshown,"previous_exposure_exclusions":inventory,
            "priority":["object","long","goal","spatial"],"maximum_rounds":3,
            "promotion":"no loss on either native metric in any paired start and at least one new standard success",
            "testing":"16 public-development holdout starts; never included in this run's prompts. Only changed modules replayed."}
    write(ROOT/"results/precommit.json",record)
    print("Registered",unshown,"excluded",len(excluded),"archived prompt files",sum(len(x["prompt_files"]) for x in inventory))


if __name__=="__main__":
    commit()
