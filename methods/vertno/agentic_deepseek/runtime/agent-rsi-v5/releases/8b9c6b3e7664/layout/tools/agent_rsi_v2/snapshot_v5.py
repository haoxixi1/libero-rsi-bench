"""Commit atomic round snapshots and analyze immutable copies while the next round runs."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import traceback


def sha(path):
    with Path(path).open("rb") as fp:
        digest=hashlib.sha256()
        for chunk in iter(lambda:fp.read(1<<20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read(path):
    return json.loads(path.read_bytes())


def frozen_dir(study, n):
    return study/"snapshots"/f"round-{n:02d}"


def snapshot(ledger, state, n):
    from rsi_store_v2 import encode
    study=ledger.dir
    final=frozen_dir(study,n)
    if final.exists():
        check(study,state,n)
        return final
    folder=final.parent
    folder.mkdir(exist_ok=True)
    approved=state["rounds"][n-1]
    label=f"round-{n:02d}"
    audit=study/"reviews"/label/"audit.json"
    packet=study/"proposals"/label/"request.json"
    reply=study/"proposals"/label/"completion.json"
    if len(state["rounds"])!=n or state.get("active") or sha(audit)!=approved["audit_sha256"]:
        raise ValueError("Round state and sealed audit do not coincide")
    if not approved["request_sha"]==read(packet)["wire_sha256"]==read(reply)["wire_sha256"]:
        raise ValueError("Proposal lineage or dispatch receipt mismatch")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)/"snapshot"
        stage.mkdir()
        with closing(sqlite3.connect(stage/"campaign.sqlite")) as db:
            ledger.db.backup(db)
            if db.execute("pragma integrity_check").fetchone()[0]!="ok":
                raise ValueError("Incomplete round database backup")
        for name in ("reviews","proposals","feedback","locks","bundles","v3-objects","trials",
                     "v3-study.json","v5-study.json","smoke.json","baseline-physical.json"):
            source=study/name
            if not source.exists():
                raise ValueError("Missing snapshot input: "+name)
            originals=[source] if source.is_file() else sorted(source.rglob("*"))
            for p in originals:
                if p.is_symlink():
                    raise ValueError("Symlink in experiment snapshot")
                if p.is_file():
                    dest=stage/p.relative_to(study)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    os.link(p,dest)
        files={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        stamp={"number":n,"nonce":state["campaign_nonce"],"request":approved["request_sha"],
               "audit":approved["audit_sha256"],"kind":approved["kind"],"task":approved["task"],
               "champion_after":state["champion"],"resets":ledger.count(),"created":utc(),"files":files}
        data=encode(stamp).encode()
        (stage/"snapshot.json").write_bytes(data)
        (stage/"snapshot.sha256").write_text(hashlib.sha256(data).hexdigest()+"\n")
        handle=os.open(stage,os.O_RDONLY)
        try:os.fsync(handle)
        finally:os.close(handle)
        os.rename(stage,final)
        handle=os.open(folder,os.O_RDONLY)
        try:os.fsync(handle)
        finally:os.close(handle)
    return final


def check(study,state,n):
    if (study/"async-reviews/HALT.json").exists():
        raise RuntimeError("Independent review found a hard defect; read its receipt before resuming")
    folder=frozen_dir(study,n)
    marker=folder/"snapshot.json"
    if n<1 or n>len(state["rounds"]) or not marker.is_file() or sha(marker)!=(folder/"snapshot.sha256").read_text().strip():
        raise ValueError("Uncommitted or damaged round snapshot")
    row=state["rounds"][n-1]
    small=read(marker)
    if (small["number"]!=n or small["nonce"]!=state["campaign_nonce"] or
            small["request"]!=row["request_sha"] or small["audit"]!=row["audit_sha256"]):
        raise ValueError("Snapshot lineage changed")
    return "continue"


def verify_wire(snapshot,label):
    from feedback_v3 import wire
    from evolution_v3 import canonical,sha as sha_bytes
    folder=snapshot/"proposals"/label
    request=read(folder/"request.json")
    body=read(folder/"prompt.json")
    images=[]
    for asset in request["images"]:
        name=asset["file"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid attachment path")
        p=snapshot/"feedback"/label/name
        if sha(p)!=asset["sha256"]:
            raise ValueError("Public input hash mismatch")
        images.append((name,p.read_bytes()))
    text,body_wire=wire(body,images,24576)
    if text.encode()!=(folder/"prompt.json").read_bytes() or sha_bytes(canonical(body_wire))!=request["wire_sha256"]:
        raise ValueError("Provider request cannot be reconstructed")
    return body,request


def analyze(study,n):
    from rsi_store_v2 import Ledger,immutable,encode
    from review_public_branches import round_metrics,describe
    from paired_diagnosis import stages
    label=f"round-{n:02d}"
    snap=frozen_dir(study,n);dest=study/"async-reviews"
    dest.mkdir(exist_ok=True)
    done=dest/(label+".json")
    if done.exists():
        return read(done)
    try:
        stamp=read(snap/"snapshot.json")
        for name,expected in stamp["files"].items():
            if sha(snap/name)!=expected:
                raise ValueError("Snapshot member changed: "+name)
        with closing(Ledger(snap,readonly=True)) as ledger:
            state=ledger.get_state();row=state["rounds"][n-1];task=row["task"]
            if len(state["rounds"])!=n or ledger.count()!=stamp["resets"] or state["active"]:
                raise ValueError("Snapshot database describes a different round")
            prompt,request=verify_wire(snap,label)
            seed=read(snap/"proposals/seed/prompt.json")
            if prompt["skills"]!=seed["skills"] or prompt["seed_task"]!=seed["tasks"][task]:
                raise ValueError("Seed and candidate tool contracts differ")
            if [q["slot"] for q in prompt["feedback"]["probes"]]!=[f"P{i:02d}" for i in range(1,9)]:
                raise ValueError("Public roster changed")
            if "dev_" in json.dumps(prompt) or "test_ood" in json.dumps(prompt) or "test_id" in json.dumps(prompt):
                raise ValueError("Private episode or sealed split identifier in a model prompt")
            ids=state["plan"]["probe"][task]
            hold=state["plan"]["validation"][task]
            if len(set(ids))!=8 or len(set(hold))!=16 or set(hold)&set(ids):
                raise ValueError("Public and blind splits overlap")
            metrics=round_metrics(state,row,ledger)
            physical={};behavior={}
            phase_parent=row["parent"]["p"]
            behavior["parent_public"]=describe(snap,ledger,task,ids,phase_parent)
            if row["kind"]=="evaluated":
                behavior["candidate_public"]=describe(snap,ledger,task,ids,f"r{n:02d}p")
                for key,letter,roster in (("probe","p",ids),("validation","v",hold)):
                    before=ledger.matched(row["parent"][letter],task,roster)
                    after=ledger.matched(f"r{n:02d}{letter}",task,roster)
                    ops=metrics["comparisons"][key]["candidate"]
                    if (len(before)!=len(roster) or len(after)!=len(roster) or ops["gpu_measured_episodes"]!=len(roster)
                            or any(ops[k] for k in ("policy_errors","provider_errors","process_issues"))):
                        raise ValueError("Unscored or suspect policy, provider, GPU or physical measurements")
                    physical[key]={"parent":stages(before),"candidate":stages(after)}
                behavior["changed_public_commands"]=sum(
                    sha(snap/"trials"/str(a["id"])/"commands.json")!=sha(snap/"trials"/str(b["id"])/"commands.json")
                    for a,b in zip(ledger.matched(phase_parent,task,ids),ledger.matched(f"r{n:02d}p",task,ids)))
            info={"round":n,"task":task,"snapshot_sha":sha(snap/"snapshot.json"),"source_resets":stamp["resets"],
                  "finished":utc(),"kind":row["kind"],"hypothesis":row.get("hypothesis"),"reason":row.get("reason"),
                  "decision":"continue","promotion":row.get("against_champion"),"physical":physical,"metrics":metrics,
                  "public_behavior":behavior,"wire_sha":request["wire_sha256"],"sources":"immutable round snapshot"}
        immutable(done,encode(info).encode())
        return info
    except BaseException as exc:
        report={"round":n,"utc":utc(),"snapshot":str(snap),"type":type(exc).__name__,"detail":str(exc),"trace":traceback.format_exc()}
        immutable(dest/(label+"-defect.json"),encode(report).encode())
        if not (dest/"HALT.json").exists():
            immutable(dest/"HALT.json",encode(report).encode())
        raise


if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    study=Path(sys.argv[1]).resolve()
    print(json.dumps({k:v for k,v in analyze(study,int(sys.argv[2])).items() if k in ("round","decision","source_resets")}))
