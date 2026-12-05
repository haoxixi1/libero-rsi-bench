"""Small development cohorts with a fixed V8.1 robot, policies and native LIBERO scoring."""
import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
V81 = ROOT.parent / "agent-rsi-v8-1"
sys.path.insert(0, str(V81 / "src"))
from run_v8 import setup
RELEASE, COMMON = setup()
from cloud_v6 import write_once
from audit_v7 import read_rows
from compare import execution
from rsi_engine_v2 import load_legacy, run_batch
from rsi_store_v2 import Ledger
from evolution_v3 import save_bindings
import bootstrap_v7

TASKS = ("long", "goal")
SEED_SHA = "813e3122efe728229798a6f413066e1e6b62e0e5e4346fc98e080bd3e614e69c"
BASE = V81 / "model/agent.json"
PLAN = ROOT / "results/precommit.json"

def read(path):
    return json.loads(path.read_bytes())

def write(path, value):
    write_once(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False)+"\n").encode())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def native():
    return load_legacy(COMMON/"tools/agent_rsi").read_protocol(COMMON/"sources/libero-rsi-bench")

def verify_base():
    assert digest(BASE) == SEED_SHA
    frozen = read(V81/"results/frozen-v81.json")
    for name, expected in frozen["files"].items():
        if digest(V81/"src"/name) != expected:
            raise ValueError("Frozen runtime changed: "+name)
    return frozen["files"]

def register():
    runtime = verify_base()
    old = read(V81/"results/precommit.json")
    original = set(e for group in ("public","unshown") for row in old[group].values() for e in row)
    exposed = {e for batch in old["previous_exposure_exclusions"] for e in batch["excluded"]}
    _, rows = native()
    salt = "AIR5023-V8.1-RSI-wrong-answer-separated-20261203"
    split = {}
    for task in TASKS:
        available = {r["episode_id"] for r in rows if r["split"]=="dev" and r["task_key"]==task+"_t0"}-original
        def rank(pool, role):
            return sorted(pool, key=lambda e: sha256(f"{salt}/{task}/{role}/{e}".encode()).hexdigest())
        train = rank(available & exposed, "training")
        fresh = rank(available-exposed, "unseen")
        if len(train)<6 or len(fresh)<7:
            raise ValueError("Insufficient distinct starts")
        split[task] = {"screen":train[:4], "reserve":train[4:6], "gate":fresh[:2], "holdout":fresh[2:7]}
    all_ids=[e for spec in split.values() for ids in spec.values() for e in ids]
    assert len(all_ids)==len(set(all_ids)) and original.isdisjoint(all_ids)
    assert all(exposed.isdisjoint(spec["gate"]+spec["holdout"]) for spec in split.values())
    write(PLAN, {"salt":salt, "split":split, "old_panel_excluded":sorted(original),
          "historical_exposure":sorted(exposed), "seed_sha256":SEED_SHA,"runtime":runtime,
          "task_order":["long","long","goal","goal"], "maximum_rounds":4,
          "eligibility":"Screen 4 training cases. If all share one outcome screen at most two extra training starts in rank order. Include the first opposite case in fourth slot. If all win skip that task; if all fail keep first four and disclose missing win control.",
          "promotion":"No paired standard or extended loss on any of four training and two private gate starts, no runtime/provider errors, at least one new standard success.",
          "freeze":"Freeze policy bytes before opening ten previously unshown dev holdout starts. Run both on the same starts; reuse only byte-identical modules.",
          "history":"Only training outcomes and decisions are provided to the policy writer. No identifiers, images, starting states or per-case outcomes from gate/holdout.",
          "extra":"Replay earlier V8.1 hard-task examples only after freezing, if changed; report separately."})
    write_once(ROOT/"model/agent.json",BASE.read_bytes())
    return read(PLAN)

def exact_cameras():
    """Keep two pairs of ordinary camera images. Observation only; no additional env step or render."""
    from evidence_v2 import Recorder
    from PIL import Image
    import numpy as np
    if getattr(Recorder,"_wrong_answer_frames",False): return
    frame, event, finish = Recorder.frame, Recorder.save_event, Recorder.finish
    def remember(self, obs, slot, info):
        if not self.folder or not obs:return
        images=obs.get("images",{})
        fixed=images.get("agentview");wrist=images.get("wrist",images.get("robot0_eye_in_hand"))
        if fixed is None or wrist is None:return
        self.__dict__.setdefault("_wrong_images",{})[slot]=(int(obs["step"]),info,fixed.copy(),wrist.copy())
    def on_frame(self, obs):
        result=frame(self,obs)
        if obs.get("step")==0 and "initial" not in self.__dict__.get("_wrong_images",{}):
            remember(self,obs,"initial",{"kind":"reset","call_id":None})
        return result
    def on_event(self,e):
        result=event(self,e)
        kind=e.get("kind")
        if kind in ("motion_check","v7_terminal_close","inspection_reading","identity","skill_receipt"):
            step=e.get("step")
            if kind=="skill_receipt" and e.get("macro_after")==e.get("macro_before"):
                return result
            obs=next((o for o in reversed(self.pair) if o.get("step")==step),None)
            if obs is not None:
                info={k:e.get(k) for k in ("kind","call_id","operation","phase","query","status") if e.get(k) is not None}
                if info.get("call_id") is None and getattr(self,"v7_active",None):
                    info["call_id"]=self.v7_active.get("call_id")
                # A passive landmark observed later at the same step must not replace the active failure.
                prior=self.__dict__.get("_wrong_images",{}).get("action")
                if not (prior and prior[0]==step and kind=="identity"):
                    remember(self,obs,"action",info)
        return result
    def on_finish(self,*args,**kwargs):
        value=finish(self,*args,**kwargs)
        for tag,(step,info,fixed,wrist) in self.__dict__.pop("_wrong_images",{}).items():
            directory=self.folder/"feedback-frames"/tag
            directory.mkdir(parents=True,exist_ok=True)
            files={}
            for name,pixels in (("agentview",fixed),("wrist",wrist)):
                path=directory/(name+".png")
                Image.fromarray(np.asarray(pixels,dtype=np.uint8)).save(path)
                files[name]={"file":path.name,"sha256":digest(path)}
            write(directory/"frame.json",{"step":step,"event":info,"images":files})
        return value
    Recorder.frame,Recorder.save_event,Recorder.finish=on_frame,on_event,on_finish
    Recorder._wrong_answer_frames=True

def run_panel(label,ids,bundle):
    plan=read(PLAN);verify_base();exact_cameras()
    allowed={e for spec in plan["split"].values() for group in spec.values() for e in group}
    if label.startswith("replay-"):
        if not (ROOT/"results/final-freeze.json").is_file():raise ValueError("Replay before freeze")
        allowed=set(sum((read(V81/"results/precommit.json")["unshown"][t] for t in TASKS),[]))
    if label.startswith("holdout-") and not (ROOT/"results/final-freeze.json").is_file():
        raise ValueError("Holdout before freeze")
    tasks,rows=native()
    dev={r["episode_id"]:r for r in rows if r["split"]=="dev"}
    if not ids or not set(ids)<=allowed & dev.keys() or len(set(ids))!=len(ids):raise ValueError("Roster mismatch")
    folder=ROOT/"runs"/label
    write(folder/"roster.json",{"ids":ids,"source_sha256":digest(bundle),"label":label})
    with closing(Ledger(folder)) as ledger:
        binding=save_bindings(folder,read(bundle))
        state=ledger.get_state() or {"schema":"air5023-v3","env":{"runtime_lock":bootstrap_v7.runtime(RELEASE),"backend":"libero"},
                    "plan":{"probe":{t:plan["split"][t]["screen"]+plan["split"][t]["reserve"] for t in TASKS}},
                    "circuit":{"blocked":False,"key":None,"consecutive":0},"rounds":[],"frozen":None,"active":None}
        ledger.save_state(state)
        out=run_batch(ledger,state,"baseline",ids,binding,dev,tasks,SimpleNamespace(mock_frames=False,retry_incomplete=False))
        if [r["eid"] for r in out]!=ids or any(r["status"]!="scored" for r in out):
            raise RuntimeError("Incomplete simulation roster "+label)
    return folder

def screen():
    plan=register(); base=ROOT/"model/agent.json"
    selected={}
    for task in TASKS:
        spec=plan["split"][task]
        primary=run_panel("screen-"+task,spec["screen"],base)
        places={e:primary.name for e in spec["screen"]}
        signs={e:x["standard"] for e,x in execution(primary,read_rows(primary,spec["screen"])).items()}
        ids=spec["screen"].copy()
        for i,e in enumerate(spec["reserve"]):
            if len(set(signs.values()))>1:break
            extra=run_panel(f"reserve-{task}-{i+1}",[e],base)
            sign=execution(extra,read_rows(extra,[e]))[e]["standard"]
            places[e]=extra.name;signs[e]=sign
            if sign!=signs[ids[0]]:ids[-1]=e
        selected[task]={"ids":ids,"sources":places,"screened_standard":signs}
        print("Screened",task,signs,"chosen",ids,flush=True)
    write(ROOT/"results/training.json",selected)
    for task in TASKS:
        run_panel("gate-"+task,plan["split"][task]["gate"],base)
    write(ROOT/"results/baseline-ready.json",{"tasks":list(TASKS)})
    print("Base panels complete",flush=True)

if __name__=="__main__":
    screen()
