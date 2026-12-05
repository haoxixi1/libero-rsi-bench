"""Run a new shared DeepSeek baseline, ten RSI rounds and the paired final evaluation on V5."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

THREAD="mcp:1f2c7119-d83d-4419-90aa-6a7872175bed"


def main(branch,tag,key):
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here))
    from engineering_v5 import init
    release,common=init(branch,tag)
    import campaign_v3 as campaign
    import round_gate_v3 as gate
    import proposal_v4 as proposals
    import runtime_v5
    import snapshot_v5 as snaps
    from formal_summary import aggregate_results,paired_dev,same_policy_repeats
    from rsi_store_v2 import Ledger,immutable
    from qualify_v5 import verify
    verify(branch,tag,require_release=True)
    if not key.is_file() or not (branch/"evidence/cache-formal.json").is_file():
        raise ValueError("Missing formal cache or provider credentials")
    runtime_v5.install()
    args=SimpleNamespace(workspace=branch,release=release,legacy=common/"tools/agent_rsi",
                         repo=common/"sources/libero-rsi-bench",key=key,gemini_thread=THREAD,
                         mock_frames=False,retry_incomplete=False)
    campaign.validate_release=lambda a:verify(branch,tag,require_release=True)
    previous_check=gate.reset_allowed
    gate.verify_review=snaps.check
    def reset_check(s,state,phase):
        if (s/"async-reviews/HALT.json").exists():
            raise RuntimeError("Independent review stopped before the next simulator reset")
        return previous_check(s,state,phase)
    gate.reset_allowed=reset_check
    legacy=campaign.load_legacy(args.legacy)
    tasks,dev=legacy.read_protocol(args.repo)
    ids={ep["episode_id"]:ep for ep in dev}
    study=branch/"runs/formal-v5"
    study.mkdir(parents=True,exist_ok=True)
    (study/"async-reviews").mkdir(exist_ok=True)
    children={}
    def launch(n):
        label=f"round-{n:02d}"
        directory=study/"async-reviews"
        if (directory/(label+".json")).is_file() or n in children:
            return
        with (directory/(label+".log")).open("ab") as log:
            children[n]=subprocess.Popen([sys.executable,"-u","-B","-I",str(here/"snapshot_v5.py"),str(study),str(n)],
                                         stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    def health():
        if (study/"async-reviews/HALT.json").exists():
            raise RuntimeError("Immutable snapshot review found a hard defect")
        for n,child in children.items():
            code=child.poll()
            if code is not None and (code or not (study/"async-reviews"/f"round-{n:02d}.json").is_file()):
                raise RuntimeError("Independent round review failed to publish a verdict")
    with legacy.writer(study),closing(Ledger(study)) as ledger:
        state=ledger.get_state()
        if not state:
            if ledger.count():
                raise ValueError("Existing resets without a shared seed")
            # Existing compatibility metadata, used by the legacy seed writer solely as a hashed experiment marker.
            public_key=branch.parent/"agent-rsi-v3/option-a/reviewer-public.pem"
            immutable(study/"locks/reviewer-public.pem",public_key.read_bytes())
            campaign.generate_seed(args,ledger,args.legacy,tasks,dev)
            state=ledger.get_state()
        marker=campaign.read(study/"v3-study.json")
        if (marker["code"]!=tag or marker["source_lock"]!=campaign.source_lock(args.repo) or
                marker["nonce"]!=state["campaign_nonce"] or state["plan"]!=campaign.preregister(dev)):
            raise ValueError("Version, source protocol or nonce mismatch")
        campaign.save(study/"v5-study.json",{"code":tag,"nonce":state["campaign_nonce"],"baseline":state["baseline"],
                      "schedule":"8 smoke + 100 fixed + up to 10 x (8 public + 16 blind) + 100 final",
                      "round_review":"immutable snapshot and parallel read-only analysis; halt before next reset on hard defect",
                      "review_lead":THREAD,"max_resets":448,"engineering_in_separate_ledger":True})
        # Recovery honors all previously scored resets. Any verified operational retry has an explicit case receipt.
        repair=study/"repairs/operational-resume.json"
        if repair.exists():
            auth=campaign.read(repair)
            if auth.get("source_tag")!=tag or auth.get("nonce")!=state["campaign_nonce"] or not auth.get("regression_sha"):
                raise ValueError("Unauthenticated operational resume")
            args.retry_incomplete=True
        report=campaign.baseline(args,ledger,state,ids,tasks)
        if not proposals.eligible(report["totals"]):
            raise ValueError("Fixed baseline below the preregistered physical capability floor")
        print(json.dumps({"stage":"baseline","totals":report["totals"],"resets":ledger.count()}),flush=True)
        for row in state["rounds"]:
            n=row["number"]
            snaps.snapshot(ledger,state,n)
            launch(n)
        while len(state["rounds"])<10:
            health()
            if state["frozen"]:
                raise ValueError("Premature campaign freeze")
            gate.next_allowed(study,state)
            if not state["active"]:
                proposals.propose(args,ledger,state)
            if state["active"]:
                campaign.evaluate(args,ledger,state,ids,tasks)
            n=len(state["rounds"])
            folder=snaps.snapshot(ledger,state,n)
            launch(n)
            print(json.dumps({"stage":"round-snapshot","n":n,"resets":ledger.count(),"source":folder.name,
                              "review_pid":children[n].pid if n in children else None}),flush=True)
        health()
        state["frozen"]=True
        ledger.save_state(state)
        rows=campaign.run_batch(ledger,state,"final",state["plan"]["final"],state["champion"],ids,tasks,args)
        if len(rows)!=100 or any(r["status"]!="scored" for r in rows):
            raise ValueError("Final comparison incomplete")
        for proc in children.values():
            proc.wait()
        health()
        if len(list((study/"async-reviews").glob("round-??.json")))!=10:
            raise ValueError("Ten asynchronous review receipts required for the final result")
        before=ledger.trials("baseline")
        paired={"per_task":paired_dev(before,rows),"same_policy_repeats":same_policy_repeats(study,before,rows),
                "agent":aggregate_results(before),"rsi":aggregate_results(rows),"total_resets":ledger.count()}
        campaign.save(study/"final-physical.json",campaign.summarize_physical(rows))
        campaign.save(study/"final-pairs.json",paired)
        print(json.dumps({"stage":"finished","resets":ledger.count(),"per_task":paired["per_task"]}),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
