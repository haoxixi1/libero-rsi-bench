"""Run up to the approved checkpoint; never freeze early or run final evaluation."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from cloud_v6 import write_once
from release_v6 import BASE,initialize
from live_v6 import propose,seed_dispatch

THREAD="mcp:1f2c7119-d83d-4419-90aa-6a7872175bed"
END=3


def run(branch,tag,key):
    release,common=initialize(branch,tag)
    import campaign_v3 as c
    import round_gate_v3 as gate
    import snapshot_v5 as snaps
    from qualify_v5 import verify
    from placement_receipt import install as instrument
    from runtime_v5 import install
    from rsi_store_v2 import Ledger
    from proposal_v4 import eligible
    verify(branch.parent/"agent-rsi-v5",BASE,require_release=True)
    att=json.loads((branch/"evidence/go-live.json").read_bytes())
    cpu=json.loads((branch/"evidence/frozen-cpu.json").read_bytes())
    cache=json.loads((branch/"evidence/cache-formal.json").read_bytes())
    if (att["release"]!=tag or att["end_round"]!=END or not att["gemini_run"] or not key.is_file() or
        cpu["frozen_release"]!=BASE or len(cpu["cases"])!=7 or cache["rows_on_start"]!=0):
        raise ValueError("Missing reviewed release, verified cache, or key")
    install();instrument()
    args=SimpleNamespace(workspace=branch,release=release,legacy=common/"tools/agent_rsi",
                         repo=common/"sources/libero-rsi-bench",key=key,gemini_thread=THREAD,
                         mock_frames=False,retry_incomplete=False)
    c.validate_release=lambda _:tag
    c.dispatch=seed_dispatch
    gate.verify_review=snaps.check
    previous=gate.reset_allowed
    def check_reset(study,state,phase):
        if (study/"async-reviews/HALT.json").exists():
            raise RuntimeError("Independent snapshot audit halted new resets")
        if phase=="final" or (phase.startswith("r") and int(phase[1:3])>END):
            raise ValueError("Operation outside the three-round authorization")
        return previous(study,state,phase)
    gate.reset_allowed=check_reset
    legacy=c.load_legacy(args.legacy)
    tasks,dev=legacy.read_protocol(args.repo)
    ids={ep["episode_id"]:ep for ep in dev}
    study=branch/"runs/formal-v6";study.mkdir(parents=True,exist_ok=True)
    reviews=study/"async-reviews";reviews.mkdir(exist_ok=True)
    children={}
    def review(n):
        label=f"round-{n:02d}"
        if n in children or (reviews/(label+".json")).exists():
            return
        with (reviews/(label+".log")).open("ab") as log:
            children[n]=subprocess.Popen([sys.executable,"-B","-I","-u",str(HERE/"review_v6.py"),str(branch),tag,str(n)],
                                         stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    def health():
        if (reviews/"HALT.json").exists() or any(p.poll() not in (None,0) for p in children.values()):
            raise RuntimeError("Independent audit found a hard defect")
    with legacy.writer(study), closing(Ledger(study)) as ledger:
        state=ledger.get_state()
        if not state:
            if ledger.count():
                raise ValueError("Existing trials with no fixed seed")
            public_key=branch.parent/"agent-rsi-v3/option-a/reviewer-public.pem"
            write_once(study/"locks/reviewer-public.pem",public_key.read_bytes())
            write_once(study/"locks/v6-release.json",(HERE/"manifest.json").read_bytes())
            c.generate_seed(args,ledger,args.legacy,tasks,dev)
            state=ledger.get_state()
        mark=c.read(study/"v3-study.json")
        if not (mark["code"]==tag and mark["source_lock"]==c.source_lock(args.repo) and
                mark["nonce"]==state["campaign_nonce"] and state["plan"]==c.preregister(dev)):
            raise ValueError("Source, identity or roster mismatch")
        setting={"version":"V6","code":tag,"physical_substrate":BASE,"baseline":state["baseline"],
                 "nonce":state["campaign_nonce"],"checkpoint":END,"max_resets_at_checkpoint":180,
                 "review":"immutable snapshot and concurrent independent analysis"}
        c.save(study/"locks/v6-study.json",setting)
        # The unchanged snapshot writer expects this metadata filename in its manifest.
        c.save(study/"v5-study.json",setting)
        report=c.baseline(args,ledger,state,ids,tasks)
        if not eligible(report["totals"]):
            raise ValueError("Shared Agent is below the physical eligibility floor")
        print(json.dumps({"stage":"baseline","totals":report["totals"],"resets":ledger.count()}),flush=True)
        for row in state["rounds"]:
            snaps.snapshot(ledger,state,row["number"]);review(row["number"])
        while len(state["rounds"])<END:
            health();gate.next_allowed(study,state)
            if state["frozen"]:
                raise ValueError("Unexpected premature freeze")
            if not state["active"]:
                propose(args,ledger,state)
            if state["active"]:
                c.evaluate(args,ledger,state,ids,tasks)
            n=len(state["rounds"]);snaps.snapshot(ledger,state,n);review(n)
            print(json.dumps({"stage":"snapshot","round":n,"resets":ledger.count()}),flush=True)
        for child in children.values():
            child.wait()
        health()
        if state["active"] or state["frozen"] or len(state["rounds"])!=END or ledger.count()>180:
            raise ValueError("Inconsistent checkpoint")
        for n in range(1,END+1):
            if c.read(reviews/f"round-{n:02d}.json")["decision"]!="continue":
                raise ValueError("Missing checkpoint review")
        c.save(study/"checkpoint-03.json",{"release":tag,"nonce":state["campaign_nonce"],"resets":ledger.count(),
               "rounds":3,"frozen":False,"baseline":state["baseline"],"champion":state["champion"]})
        print(json.dumps({"stage":"checkpoint_complete","resets":ledger.count()}),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
