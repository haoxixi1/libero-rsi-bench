"""Drive the preregistered V2 stages. The default prepares the next model request without sending it."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
import deepseek_v2 as cloud
import rsi_engine_v2 as engine
from contextlib import closing
from rsi_store_v2 import MAX_RESETS, Ledger, encode, immutable

HERE=Path(__file__).resolve().parent


class RejectedOutput(ValueError):
    def __init__(self,path):
        self.path=path
        super().__init__("The model returned an unusable proposal; its response is recorded at "+str(path))


def check_previous_send(directory):
    completion=directory/"completion.json"
    if completion.is_file():
        receipt=engine.read_json(completion)
        if receipt.get("generation_status")=="content_invalid" and receipt.get("identity_verified") is True:
            raise RejectedOutput(directory)
        raise ValueError("A response already exists. Inspect its provider identity or transport receipt before continuing")
    prepared=directory/"request.json"
    if (directory/"dispatch.json").exists() or (directory/"answer.txt").exists():
        raise ValueError("Model dispatch may already have occurred; do not sample another answer")
    if not prepared.is_file() or engine.read_json(prepared).get("dispatch_protocol")!="before-chat-v1":
        raise ValueError("Cannot establish that this earlier generation was never dispatched")


def generation(args, study, job, action):
    root=study/"proposals"/job
    prefix="send" if args.send else "replay" if args.replay_dir else "prepared"
    tries=sorted(root.glob(prefix+"-*"))
    if tries:
        previous=tries[-1]
        if (previous/"receipt.json").is_file():return previous,True
        if prefix=="prepared" and (previous/"request.json").is_file():return previous,False
        if prefix=="send":check_previous_send(previous)
        if not args.retry_generation:
            raise ValueError(f"Incomplete {job} {prefix} request at {previous}; inspect its recorded prompt/answer before an explicit --retry-generation")
    output=root/f"{prefix}-{len(tries)+1:03d}"
    flags=["--out",str(output),"--v1-tools",str(args.v1_tools)]
    if args.send:flags+=["--send","--key-file",str(args.key_file)]
    if args.replay_dir:flags+=["--replay-response",str(args.replay_dir/(job+".json"))]
    try:
        result=cloud.run(cloud.parser().parse_args(flags+action))
    except Exception:
        if args.send and (output/"completion.json").is_file():
            check_previous_send(output)
        raise
    return output,result.get("mode")!="prepared_only"


def run(args):
    args.repo=args.repo.resolve()
    args.v1_tools=args.v1_tools.resolve()
    study=engine.protect(args.study,args.repo)
    focus=engine.focus_order(args.focus_order)
    if args.send and not args.key_file:raise ValueError("Real generation needs --send with --key-file")
    if args.send and args.backend=="mock":raise ValueError("Use offline response replay for a mock campaign")
    if args.replay_dir and args.backend=="libero":raise ValueError("Offline replay cannot supply real-experiment model provenance")
    legacy=engine.load_legacy(args.v1_tools)
    def call(*action):
        prefix=["--repo",str(args.repo),"--study",str(study),"--v1-tools",str(args.v1_tools)]
        if args.retry_incomplete:prefix+=["--retry-incomplete"]
        return engine.run_cli(engine.parser().parse_args(prefix+list(action)))
    def pending(path,job):
        return {"status":"request_prepared","job":job,"request":str(path/"request.json"),"network_calls":0}
    with legacy.writer(study/"orchestration"):
        immutable(study/"locks"/"campaign.json",(encode({"backend":args.backend,"max_rounds":args.max_rounds,"focus_order":focus})+"\n").encode())
        initialized=False
        if (study/"campaign.sqlite").is_file():
            with closing(Ledger(study,readonly=True)) as db:initialized=db.get_state() is not None
        if not initialized:
            if args.backend=="libero" and args.send:
                runtime=engine.real_runtime(args.runtime_lock,args.gpu_preflight)
                engine.live_stack(runtime, study/"locks"/"live-provider.json")
            seed=args.seed_dir;receipt=args.seed_receipt
            if seed is None:
                if args.backend=="mock" and not args.replay_dir:
                    seed=HERE
                else:
                    seed,ready=generation(args,study,"seed",["seed","--repo",str(args.repo)])
                    if not ready:return pending(seed,"seed")
                    if args.backend=="libero":receipt=seed/"receipt.json"
            flags=["--backend",args.backend,"--seed-dir",str(seed),"--focus-order",args.focus_order]
            if receipt:flags+=["--seed-receipt",str(receipt)]
            if args.runtime_lock:flags+=["--runtime-lock",str(args.runtime_lock)]
            if args.gpu_preflight:flags+=["--gpu-preflight",str(args.gpu_preflight)]
            call("init",*flags)
        elif args.backend=="libero":
            stored_runtime=study/"locks"/"runtime.json"
            stored_preflight=study/"locks"/"gpu-preflight.json"
            for requested,stored in ((args.runtime_lock,stored_runtime),(args.gpu_preflight,stored_preflight)):
                if requested and engine.asset_hash(requested)!=engine.asset_hash(stored):
                    raise ValueError("Resume requires the same archived runtime and GPU preflight")
        status=call("status")
        if status["backend"]!=args.backend:raise ValueError("Existing study uses a different backend")
        if status["frozen"]:return call("final")
        if args.backend=="libero" and args.send and initialized:
            runtime=engine.real_runtime(stored_runtime,stored_preflight)
            engine.live_stack(runtime,study/"locks"/"live-provider.json")
        smoke=call("smoke")
        if not (smoke["passed"] or args.backend=="mock" and smoke["mock_schedule_rehearsed"]):
            return {"status":"smoke_incomplete_or_gate_failed","gate":smoke}
        baseline=call("baseline")
        if baseline["scored"]!=100:raise ValueError("Baseline is incomplete; inspect interrupted attempts")
        counts=baseline["physical"]["totals"]
        if args.backend=="libero" and not (counts["standard"] or counts["extended"] or counts["one_physical_subgoal"]):
            return {"status":"baseline_without_a_physical_subgoal","physical":baseline["physical"],"complete":False}
        while True:
            status=call("status");rounds=status["rounds"]
            active=rounds[-1] if rounds and "decision" not in rounds[-1] else None
            n=active["number"] if active else len(rounds)+1
            if not active and (n>args.max_rounds or status["reserved_resets"]+24+100>MAX_RESETS):break
            job=f"round-{n:02d}"
            if active:
                # Continue the exact patch already registered by the engine.
                current=study/"patches"/f"{n:02d}"
                call("round","--patch",str(current/"request.json"))
                continue
            selection=call("select")
            task=selection["task"]
            if task is None:break
            packet=study/"feedback"/job/"feedback.json"
            if not packet.is_file():call("feedback","--task",task,"--out",str(packet.parent))
            fb=engine.read_json(packet)
            if fb["task"]!=task or fb["selected_bundle"]!=status["pool"][task]["version"]:
                raise ValueError("Prepared feedback belongs to a different task parent")
            action=["patch","--feedback",str(packet)]
            if args.backend=="libero":action+=["--seed-receipt",str(study/"receipts"/"v0.json")]
            try:
                prop,ready=generation(args,study,job,action)
            except RejectedOutput as rejected:
                call("record-rejected","--task",task,"--completion",str(rejected.path/"completion.json"))
                continue
            if not ready:return pending(prop,job)
            flags=["--patch",str(prop/"patch.json")]
            if args.backend=="libero":flags+=["--model-receipt",str(prop/"receipt.json")]
            call("round",*flags)
        call("freeze")
        return call("final")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--study",type=Path,required=True)
    p.add_argument("--backend",choices=("mock","libero"),required=True)
    p.add_argument("--v1-tools",type=Path,default=HERE.parent/"agent_rsi")
    p.add_argument("--runtime-lock",type=Path);p.add_argument("--gpu-preflight",type=Path)
    p.add_argument("--seed-dir",type=Path);p.add_argument("--seed-receipt",type=Path)
    p.add_argument("--max-rounds",type=int,choices=range(11),default=10)
    p.add_argument("--focus-order",default="adaptive",help="adaptive (default) or an explicitly preregistered repeating order")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--send",action="store_true");mode.add_argument("--replay-dir",type=Path,help="offline seed.json and round-01.json through round-10.json provider response envelopes")
    p.add_argument("--key-file",type=Path);p.add_argument("--retry-generation",action="store_true",
                   help="explicitly allow another model request after an interrupted or rejected generation")
    p.add_argument("--retry-incomplete",action="store_true",help="charge another reset to retry a failed/reserved simulator slot")
    return p


if __name__=="__main__":
    raise SystemExit("The V3 release uses campaign_v3.py, one reviewed round per invocation.")

