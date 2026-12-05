"""Cross-check production entry points against the Windows public-only replay, without API access or resets."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from archive_public import json_field
from cloud_v6 import hashed,wire,write_once,rgb_wire_hash
from contract_v6 import MAX_TOKENS,compact
from live_v6 import build
from prompt_v6 import seed
from release_v6 import BASE,initialize


def read(path):
    return json.loads(path.read_bytes())


def check(branch,tag):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU review requires hidden GPUs")
    release,common=initialize(branch,tag)
    from runtime_v5 import install
    from placement_receipt import install as instrument
    install();instrument()
    import campaign_v3 as c
    import deepseek_v2 as provider
    from qualify_v5 import verify
    from rsi_store_v2 import Ledger
    from deepseek_v2 import wire_payload
    from static_v6 import check as check_contract
    compiler_report=check_contract()
    v5=branch.parent/"agent-rsi-v5"
    verify(v5,BASE,require_release=True)
    expected=read(branch/"evidence/offline-checks.json")
    archive=v5/"runs/formal-v5"
    results=[]
    with TemporaryDirectory(dir=branch/"evidence") as temp, closing(Ledger(archive,readonly=True)) as ledger:
        work=Path(temp); study=work/"study";study.mkdir()
        (study/"trials").symlink_to(archive/"trials",target_is_directory=True)
        (study/"locks").mkdir()
        key=(branch.parent/"agent-rsi-v3/option-a/reviewer-public.pem").read_bytes()
        (study/"locks/reviewer-public.pem").write_bytes(key)
        args=SimpleNamespace(workspace=branch,release=release,legacy=common/"tools/agent_rsi",repo=common/"sources/libero-rsi-bench",
                             key=None,gemini_thread="offline-preflight")
        legacy=c.load_legacy(args.legacy);tasks,development=legacy.read_protocol(args.repo)
        def dispatch(folder,original,images,credential,legacy_path):
            assert not images and credential is None
            if "static_error" in original:
                from static_v6 import diagnostics
                original=diagnostics(original)
            body=seed(original)
            text,outgoing=wire(body,{},[])
            if folder.name=="seed":
                assert hashed(compact(outgoing))==expected["seed_sha"],"Production zero-shot input differs from replay"
            write_once(folder/"prompt.json",compact(body).encode())
            return read(archive/"proposals"/folder.name/"completion.json")
        c.validate_release=lambda _:tag
        c.dispatch=dispatch
        with closing(Ledger(study)) as new:
            c.generate_seed(args,new,args.legacy,tasks,development)
            state=new.get_state()
            assert new.count()==0
        ledger.dir=study
        for i,result in enumerate(expected["public_replay"],1):
            label=f"round-{i:02d}"; field=f"rounds[{i-1}]."
            task=json_field(ledger.db,field+"task"); phase=json_field(ledger.db,field+"parent.p")
            state["pool"][task]=[{"p":phase}]
            original=read(archive/"proposals"/label/"prompt.json")
            old={"task":original["parent_source"],"helper":original["bound_helper_source"]}
            body,pics,fr=build(ledger,state,task,old,original["offered_sources"])
            text,payload=wire(body,pics,fr)
            actual=hashed(compact(payload))
            same_rgb=rgb_wire_hash(payload,fr)
            if same_rgb!=result["rgb_wire_sha256"]:
                raise ValueError(f"Text, settings or pixels differ in R{i:02d}: {same_rgb} vs {result['rgb_wire_sha256']}")
            # Old and new providers must encode the exact same pixels at the same provider fidelity.
            first=fr[0];name=first["file"];data=pics[name]
            asset={"file":name,"camera":"agentview","step":1,"width":first["width"],"height":first["height"]}
            _,prior=wire_payload({"feedback":{"attachments":[asset]}},[(name,data)],MAX_TOKENS)
            assert {k:v for k,v in prior.items() if k!="messages"}=={k:v for k,v in payload.items() if k!="messages"}
            assert [m["role"] for m in prior["messages"]]==[m["role"] for m in payload["messages"]]
            assert prior["messages"][1]["content"][2]==payload["messages"][1]["content"][2]
            results.append({"round":i,"task":task,"sha":actual,"chars":len(text),"images":len(pics),
                            "rgb_wire_sha256":same_rgb,"same_compressed_wire":actual==result["wire_sha256"]})
            (study/"proposals"/label).symlink_to(archive/"proposals"/label,target_is_directory=True)
            row={"number":i,"task":task,"kind":json_field(ledger.db,field+"kind"),"parent":{"p":phase},
                 "against_champion":{"promoted":bool(json_field(ledger.db,field+"against_champion.promoted"))}}
            if row["kind"]=="rejected":
                row["reason"]=json_field(ledger.db,field+"reason")
            state["rounds"].append(row)
    return {"result":"PASS","release":tag,"physics":BASE,"zero_shot_sha":expected["seed_sha"],
            "frozen_method_contract":compiler_report,
            "all_live_inputs":results,"frozen_transport_and_pixel_equality":True,"new_resets":0,"paid_calls":0}


if __name__=="__main__":
    b=Path(sys.argv[1]).resolve()
    if sys.argv[3]=="physics":
        from frozen_cpu_check import run
        data=run(b.parent/"agent-rsi-v5",BASE);name="frozen-cpu.json"
    else:
        data=check(b,sys.argv[2]);name="remote-public-checks.json"
    write_once(b/"evidence"/name,compact(data).encode())
    print(json.dumps({"file":name,"result":"PASS","release":sys.argv[2]}))
