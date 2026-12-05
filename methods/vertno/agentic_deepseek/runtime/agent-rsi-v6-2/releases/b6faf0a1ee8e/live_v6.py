"""Build one real proposal exclusively from as-of-time public V6 traces."""
from functools import lru_cache
import json
from pathlib import Path
import re

from archive_public import details, digest, guard_phase, upright
from brief_v6 import prepare
from cloud_v6 import complete, write_once
from contract_v6 import SKILLS_V6, compact
from parser_v6 import candidate
from prompt_v6 import seed
from signals_v6 import upgrade


def read(path):
    return json.loads(path.read_bytes())


def public_group(study, ledger, state, task, phase):
    guard_phase(phase)
    rows=details(ledger.db,task,phase,state["plan"]["probe"][task],study_prefix="")
    for row in rows:
        root=study/row["root"]
        events=(root/"measurements.jsonl").read_bytes()
        commands=(root/"commands.json").read_bytes()
        row.update(events=[json.loads(line) for line in events.splitlines() if line],trace_hash=digest(events),command_hash=digest(commands))
        if len(json.loads(commands))!=row["macros"]:
            raise ValueError("Incomplete public command transcript")
    return rows


def seed_dispatch(directory, original, images, key, legacy):
    import deepseek_v2
    if images:
        raise ValueError("Unexpected demonstration in zero-shot baseline")
    if "static_error" in original:
        from static_v6 import diagnostics
        original=diagnostics(original)
    return complete(directory,seed(original),{},[],deepseek_v2,key,legacy)


def build(ledger,state,task,old,offered):
    from policy_review_v2 import public_contract
    study=ledger.dir
    n=len(state["rounds"])+1
    meta=[]
    groups={}
    for record in state["rounds"]:
        label=record["number"];phase=record["parent"]["p"]
        entry={"n":label,"task":record["task"],"parent_phase":phase,"kind":record["kind"],
               "promoted":bool((record.get("against_champion") or {}).get("promoted"))}
        if record["kind"]=="rejected":
            entry["reason"]=record["reason"]
        meta.append(entry)
        if record["task"]==task and record["kind"]=="evaluated":
            for p in (phase,f"r{label:02d}p"):
                if (task,p) not in groups:
                    groups[task,p]=public_group(study,ledger,state,task,p)
    phase=state["pool"][task][-1]["p"]
    if (task,phase) not in groups:
        groups[task,phase]=public_group(study,ledger,state,task,phase)
    meta.append({"n":n,"task":task,"parent_phase":phase})
    rows=groups[task,phase]
    baseline=read(study/"proposals/seed/prompt.json")
    original={"seed_task":baseline["tasks"][task],"skills":SKILLS_V6,"policy_contract":public_contract(),
              "parent_source":old["task"],"bound_helper_source":old["helper"],"offered_sources":offered,
              "helper_options":{"current_sha256":digest(old["helper"].encode())},
              "feedback":{"task":task,"parent_sha256":digest(old["task"].encode()),
                          "probes":[{"slot":r["slot"],"official":r["official"],"macros":r["macros"]} for r in rows]}}
    allowed={f["path"]:f["sha"] for grp in groups.values() for r in grp for f in r["frames"]}
    @lru_cache(maxsize=90)
    def image_at(path,sha):
        if allowed.get(path)!=sha or not (study/path).resolve().is_relative_to((study/"trials").resolve()):
            raise ValueError("Unregistered source image")
        return upright((study/path).read_bytes(),sha)
    body,images,inventory=prepare(n,original,meta,groups,study/"proposals",lambda f:image_at(f["path"],f["sha"]))
    upgrade(body,n,meta,groups,study/"proposals")
    if baseline["skills"]!=body["skills"] or any(c["policy"]!="parent" and int(c["policy"][1:3])>=n for c in body["case_timelines"]):
        raise ValueError("Interface or evidence chronology mismatch")
    return body,images,inventory


def propose(args, ledger, state):
    import campaign_v3 as c
    import deepseek_v2
    from evolution_v3 import candidate as frozen_candidate
    from proposal_v4 import eligible
    from round_gate_v3 import next_allowed
    if not eligible(state["baseline_report"]["totals"]):
        raise ValueError("Agent is below the pre-registered physical capability floor")
    study=ledger.dir
    next_allowed(study,state)
    n=len(state["rounds"])+1
    public={t:c.public_rows(ledger,state,t,state["pool"][t][-1]) for t in c.TASKS}
    t=c.choose_task(state["rounds"],public);parent=state["pool"][t][-1];champ=state["champion_ref"][t]
    old=c.load_bindings(study,parent["bundle"])[1][t];offered=c.offers(study,state)
    body,images,inventory=build(ledger,state,t,old,offered)
    label=f"round-{n:02d}";folder=study/"proposals"/label
    artifacts=study/"feedback"/label
    for name,data in images.items():
        write_once(artifacts/name,data)
    write_once(artifacts/"image-origins.json",compact(inventory).encode())
    from prompt_v6 import render
    if re.search(r"\b(dev_\d+|test_id|test_ood|r\d{2}v)\b",render(body),re.I):
        raise ValueError("Non-public run identity in proposal")
    answer=complete(folder,body,images,inventory,deepseek_v2,args.key,args.legacy)
    c.confirm_model(c.read(study/"proposals/seed/completion.json"),answer)
    record={"number":n,"task":t,"parent":parent,"champion_before":champ,"request_sha":answer["wire_sha256"],
            "usage":answer["usage"],"provider_id":answer["id"]}
    try:
        if answer["finish_reason"]!="stop":
            raise ValueError("Proposal output truncated")
        new,diff,note=candidate(old,answer["text"],t,offered,frozen_candidate)
        parsed=c.normalize(json.loads(answer["text"]))
        sources=c.load_bindings(study,state["champion"])[1];sources[t]=new
        bundle=c.save_bindings(study,sources);module=c.load_bindings(study,bundle)[0][t]
        seen={c.load_bindings(study,state["baseline"])[0][t]}|{r["module"] for r in state["rounds"] if r["task"]==t and "module" in r}
        if module in seen:
            raise ValueError("Duplicate executable policy already evaluated")
        write_once(folder/"change.diff",diff.encode());c.save(folder/"generation-note.json",note)
        record.update(module=module,bundle=bundle,hypothesis=parsed["hypothesis"],expected_stage=parsed["expected_stage"],diff_sha256=c.sha(diff))
    except (TypeError,ValueError,SyntaxError,KeyError) as exc:
        record.update(kind="rejected",reason=str(exc),resets=0,public_note={"round":n,"reason":str(exc),"simulated":False})
        c.review_record(study,state,n,record,{"round":n,"task":t,"outcome":"rejected before any reset","reason":str(exc),
            "usage":answer["usage"],"model_proposal":answer["text"],"request_sha":record["request_sha"],"parent_public":c.case_summary(study,public[t])})
        ledger.save_state(state)
        return
    state["active"]=record;ledger.save_state(state)
