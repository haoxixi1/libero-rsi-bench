"""Assemble the model-facing payload from as-of-time public evidence; handles never encode episode IDs."""
import ast
from collections import Counter
import json
from pathlib import Path
import re

from contract_v6 import BUDGET, FIELDS, RULES, SKILLS_V6, STAGES, compact, language_contract
from public_evidence import (compact_place, history_features, lift_measurements, public_diff, receipts,
                             summarize_row, timeline)

MEASUREMENTS = ("Eight paired public starts for the parent. official = native extended-cutoff success; it can interrupt a tool. "
                "stages = consecutive measured checks per target (0 = none). null = unknown. still_holding needs evidence beyond jaw width. "
                "first_blocker = first failed tool receipt; stage_gap = first failed/missing process check. Contact alone does not confirm lift. "
                "named_reads/surveys = [confirmed,attempted]. Historical place counts are first-grid single sites; an unlogged internal resurvey is unknown. "
                "two_slot_found means pair existence when checked. Survey motions do not count as payload transport. "
                "Image event_step is the decision, step the exposure. Paired outcomes use [before,after,gained,lost].")

def read_public_proposal(folder):
    path=Path(folder)
    if not re.fullmatch("round-[0-9]{2}",path.name):
        raise ValueError("Unexpected proposal source")
    record=json.loads((path/"completion.json").read_bytes())
    try:
        reply=json.loads(record["text"])
    except (TypeError,ValueError):
        return {}
    if not isinstance(reply,dict):
        return {}
    if set(reply)=={"type","reply"} and isinstance(reply["reply"],dict):
        reply=reply["reply"]
    return {k:reply[k] for k in ("hypothesis","expected_stage","edits","type") if k in reply}

def edit_signals(parent,edits):
    after=parent
    for edit in edits or []:
        old,new=edit["old"],edit["new"]
        if after.count(old)!=1:
            return {}
        after=after.replace(old,new,1)
    def calls(source):
        totals=Counter(); params={}
        for node in ast.walk(ast.parse(source)):
            f=node.func if isinstance(node,ast.Call) else None
            if not isinstance(f,ast.Attribute) or not isinstance(f.value,ast.Name) or f.value.id!="skills":
                continue
            totals[f.attr]+=1
            for kw in node.keywords:
                if kw.arg in ("grasp_rank","lift_m","reserve_slot","travel_m","pull_steps","side") or (kw.arg=="approach_m" and f.attr=="open_drawer"):
                    params.setdefault(f.attr+"."+kw.arg,set()).add(ast.unparse(kw.value))
        return totals,params
    try:
        a,pa=calls(parent);b,pb=calls(after)
    except SyntaxError:
        return {}
    ops={k:[a[k],b[k]] for k in ("pick","place","open_drawer","recover_grasp") if a[k]!=b[k]}
    args={k:[",".join(sorted(pa.get(k,()))) or "omitted",",".join(sorted(pb.get(k,()))) or "omitted"]
          for k in sorted(set(pa)|set(pb)) if pa.get(k)!=pb.get(k)}
    return {k:v for k,v in (("call_sites_before_after",ops),("explicit_args_before_after",args)) if v}

def prior_history(n,task,meta,groups,proposals):
    out=[]
    for m in meta:
        r=m["n"]
        if r>=n or m["task"]!=task:
            continue
        folder=proposals/f"round-{r:02d}"
        raw=read_public_proposal(folder)
        words=(raw.get("hypothesis") or "").split()
        excerpt=" ".join(words[:28])+("…" if len(words)>28 else "")
        h={"round":r,"expected_stage":raw.get("expected_stage"),"hypothesis_excerpt":excerpt}
        if m["kind"]!="evaluated":
            h.update(outcome="not_executed",reason=m.get("reason"),commands_changed=None)
            if raw.get("type")=="json_object":
                h["extra_field_in_old_reply"]={"type":"json_object"}
        else:
            before,after=groups[task,m["parent_phase"]],groups[task,f"r{r:02d}p"]
            diff=public_diff(before,after)
            h.update(diff)
            h["outcome"]=("promoted" if m["promoted"] else "identical_public_commands" if diff["commands_changed"]==0
                          else "not_promoted")
            h["measured_forks"]=history_features(after)
        former=json.loads((folder/"prompt.json").read_bytes())
        parent_source=former["sources"]["parent_source"] if "sources" in former else former["parent_source"]
        edits=edit_signals(parent_source,raw.get("edits"))
        if edits:
            h["code_changes"]=edits
        out.append(h)
    return out

def case_selection(task,rows,previous):
    def peak(r):
        return max(r["stages"].values(),default=0)
    def categories(r):
        return {c["operation"] for c in receipts(r)}
    def have_place(r):
        return "place" in categories(r)
    if task=="spatial":
        lifting=[r for r in rows if lift_measurements(r["events"])]
        def obj(r):
            return lift_measurements(r["events"])[-1]["object_mm"]
        confirmed=[r for r in lifting if peak(r)>=3]
        missed=[r for r in lifting if peak(r)<3]
        if confirmed and missed:
            return [("parent",min(confirmed,key=lambda r:(obj(r),r["slot"]))),
                    ("parent",max(missed,key=lambda r:(obj(r),r["slot"])))]
    if task=="goal":
        wins=[r for r in rows if r["official"]]
        misses=[r for r in rows if not r["official"]]
        if wins and misses:
            return [("parent",max(wins,key=peak)),("parent",max(misses,key=peak))]
    placed=[r for r in rows if have_place(r)]
    if previous and task in ("object","long"):
        phase,others=previous
        with_sites=[r for r in others if any(compact_place(c)["single_sites"] is not None
                                              for c in receipts(r) if c["operation"]=="place")]
        if placed and with_sites:
            peer=next((r for r in placed if any(s["slot"]==r["slot"] for s in with_sites)),placed[0])
            match=next((r for r in with_sites if r["slot"]==peer["slot"]),with_sites[0])
            return [("parent",peer),(phase,match)]
    one=max(rows,key=lambda r:(r["official"],have_place(r),peak(r)))
    options=[r for r in rows if r["slot"]!=one["slot"]]
    if previous and task in ("object","long"):
        label,others=previous
        # A changed operation sequence on a paired start can distinguish the effect of a prior edit.
        prior=next(r for r in others if r["slot"]==one["slot"])
        if categories(prior)!=categories(one):
            return [("parent",one),(label,prior)]
    two=max(options,key=lambda r:(categories(r)!=categories(one),peak(r),r["macros"]))
    return [("parent",one),("parent",two)]

def frame_events(row, case):
    steps=sorted({x["step"] for x in row["frames"]})
    if not steps:
        raise ValueError("Public case has no recorded camera events")
    targets=[]
    places=[e for e in case["key_events"] if e.get("op")=="place"]
    lifts=[e for e in case["key_events"] if e.get("event")=="test_lift"]
    pictured_places=[e for e in places if e["step"] in steps]
    anchor=(pictured_places[-1]["step"] if pictured_places else places[-1]["step"] if places else lifts[-1]["step"] if lifts else
            case["key_events"][-1]["step"] if case["key_events"] else steps[-1])
    if row["official"] and row.get("censored"):
        anchor=row["censored"][-1]["terminal_step"]
    nearest=min(steps,key=lambda s:(abs(anchor-s),-s))
    targets.append((nearest,anchor))
    earlier=[s for s in steps if s<nearest]
    if earlier:
        targets.append((earlier[-1],anchor))
    targets.extend((s,anchor) for s in sorted(steps,key=lambda s:abs(anchor-s)) if s not in {x[0] for x in targets})
    return targets

def choose_frames(pairs, images, load_image):
    """Two views per case before any context picture. Associate a shared verified frame to both cases when necessary."""
    used,used_pixels,files,audit={},{},{},[]
    plans=[frame_events(row,c) for (_,row),c in zip(pairs,images)]
    def put(ci,step,camera,anchor):
        role,row=pairs[ci]
        frame=next((f for f in row["frames"] if f["step"]==step and f["camera"]==camera),None)
        if frame is None:
            return False
        raw,pixels,size=load_image(frame)
        from archive_public import digest
        blob_sha=digest(raw); key=(row["slot"],step,camera,pixels)
        name=used.get(key) or used_pixels.get(pixels)
        if name is None:
            if len(files)>=6:
                return False
            name=f"F{len(files)+1:02d}.png"
            files[name]=raw
            audit.append({"file":name,"sha256":blob_sha,"rgb_sha256":pixels,"width":size[0],"height":size[1],"origins":[]})
            used[key]=name;used_pixels[pixels]=name
        record=next(a for a in audit if a["file"]==name)
        origin={"policy":role,"phase":row["phase"],"slot":row["slot"],"step":step,"camera":camera,
                "archive_path":frame["path"],"source_sha256":frame["sha"]}
        if origin not in record["origins"]:
            record["origins"].append(origin)
        label={"file":name,"step":step,"camera":camera,"event_step":anchor}
        if label not in images[ci]["frames"]:
            images[ci]["frames"].append(label)
        return True
    for ci,plan in enumerate(plans):
        step,anchor=plan[0]
        for camera in ("agentview","wrist"):
            put(ci,step,camera,anchor)
    for ci,plan in enumerate(plans):
        if len(plan)>1:
            step,anchor=plan[1]
            put(ci,step,"agentview",anchor)
    if len(files)<4:
        for ci,plan in enumerate(plans):
            for step,anchor in plan:
                for camera in ("wrist","agentview"):
                    put(ci,step,camera,anchor)
                    if len(files)>=4:
                        break
                if len(files)>=4:
                    break
    if any(not c["frames"] for c in images) or not 1<=len(files)<=6:
        raise ValueError("Insufficient original public pictures for representative cases")
    return files,audit

def prepare(n, original, meta, groups, proposals, load_image):
    m=meta[n-1]; task=m["task"]; fb=original["feedback"]
    if fb["task"]!=task or set(original["skills"])!=set(SKILLS_V6):
        raise ValueError("Mismatch to real historical request")
    rows=groups[task,m["parent_phase"]];modelrows=[summarize_row(r) for r in rows]
    if [r["slot"] for r in modelrows]!=[p["slot"] for p in fb["probes"]]:
        raise ValueError("Lost or resequenced public starting slots")
    for old,new in zip(fb["probes"],modelrows):
        if old["official"]!=new["official"] or old["macros"]!=new["macros_used"]:
            raise ValueError("Public table contradicts frozen dispatch")
    previous=next((r for r in reversed(meta[:n-1]) if r["kind"]=="evaluated" and r["task"]==task),None)
    peer=(f"R{previous['n']:02d}_candidate",groups[task,f"r{previous['n']:02d}p"]) if previous else None
    cases=case_selection(task,rows,peer)
    timelines=[timeline(row,role) for role,row in cases]
    files,audit=choose_frames(cases,timelines,load_image)
    if any(c["policy"]!="parent" and int(c["policy"][1:3])>=n for c in timelines):
        raise ValueError("Look-ahead in example case")
    sources={"parent_sha256":fb["parent_sha256"],"parent_source":original["parent_source"],
             "bound_helper_sha256":original["helper_options"]["current_sha256"],
             "bound_helper_source":original["bound_helper_source"]}
    if original["offered_sources"]:
        sources["offered_helpers"]=original["offered_sources"]
    brief={"task":{"key":task,**original["seed_task"]},"rules":RULES,"allowed_python":language_contract(original["policy_contract"]),
           "response_schema":FIELDS,"action_budget":BUDGET,"stage_definition":STAGES,
           "skills":SKILLS_V6,"sources":sources,"public_evidence_key":MEASUREMENTS,"public_starts":modelrows,
           "case_timelines":timelines,"prior_public_attempts":prior_history(n,task,meta,groups,proposals)}
    return brief,files,audit
