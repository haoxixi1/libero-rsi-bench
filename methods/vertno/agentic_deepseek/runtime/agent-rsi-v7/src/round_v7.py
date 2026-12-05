"""One mutation, public traces only; evaluate immutable policy on preregistered starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap_v7 as boot
from pilot_v7 import PUBLIC,run
from audit_v7 import overview,read_rows,measure,screen,values,compact_summary
from model_v7 import write,manual,send
PUBLIC_NAMES={"spatial":("P01","P05","P06"),"object":("P02","P06","P03"),
              "goal":("P01","P04","P06"),"long":("P05","P03","P01")}

def proposal_text(raw):
    # The provider sometimes adds a response-format wrapper around a complete JSON
    # object. Accept only an exact, unambiguous inner object; never edit its contents.
    m=re.match(r'\s*\{\s*"type"\s*:\s*"json_object"\s*,\s*"response"\s*:\s*',raw)
    if not m:return raw,None
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs):raise ValueError("Duplicate proposal field")
        return obj
    decoded,end=json.JSONDecoder(object_pairs_hook=unique).raw_decode(raw,m.end())
    remainder=raw[end:].strip()
    if not isinstance(decoded,dict) or remainder not in ("","}"):raise ValueError("Ambiguous provider wrapper")
    inner=raw[m.end():end]
    return inner,{"wrapper":"json_object/response","missing_outer_close":remainder=="",
                  "start_utf8":len(raw[:m.end()].encode()),"end_utf8":len(raw[:end].encode()),
                  "raw_sha256":sha256(raw.encode()).hexdigest(),"inner_sha256":sha256(inner.encode()).hexdigest()}

def metadata_text(text):
    def unique(pairs):
        v=dict(pairs)
        if len(v)!=len(pairs):raise ValueError("Duplicate proposal field")
        return v
    raw=json.loads(text,object_pairs_hook=unique)
    if not isinstance(raw,dict) or "optional" not in raw:return text,None
    required={"edits","task","expected_stage","hypothesis","parent_sha256"}
    if set(raw)!=required|{"optional"} or not isinstance(raw["optional"],dict) or set(raw["optional"])!={"diagnosis"} or not isinstance(raw["optional"]["diagnosis"],str):
        raise ValueError("Ambiguous optional metadata layout")
    def canonical(value):
        return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    comparable=canonical({k:raw[k] for k in required})
    raw["diagnosis"]=raw.pop("optional")["diagnosis"]
    norm=canonical(raw)
    if canonical({k:json.loads(norm)[k] for k in required})!=comparable:raise ValueError("Changed executable fields")
    return norm,{"change":"optional.diagnosis to diagnosis only","raw_object_sha256":sha256(text.encode()).hexdigest(),
                 "normalized_object_sha256":sha256(norm.encode()).hexdigest(),"unchanged_core_sha256":sha256(comparable.encode()).hexdigest()}

def response_instructions(folder,legacy):
    flat=("Return one flat JSON object. Its five required top-level fields are task, parent_sha256, "
          "expected_stage, hypothesis and edits. Copy the parent hash and task. expected_stage is S1, S2, "
          "S3, S4 or S5. Give a public, falsifiable hypothesis. edits is a list of {old, new} pairs; "
          "each old string must occur once in the parent. Optional top-level fields are diagnosis (text), "
          "reflection (object with alternative and falsifier), and helper (base_sha256 + source, or "
          "use_sha256 for an offered binding). If edits is empty a genuine helper change is required. "
          + legacy["limits"]+" Return the task object directly, without a wrapper.")
    recorded=folder/"prompt.json"
    if recorded.is_file():
        # On replay use the exact, already-dispatched schema and let the provider
        # adapter recheck the full wire hash. A new request always uses the flat form.
        saved=json.loads(recorded.read_bytes())["response_contract"]
        if saved!=legacy and saved!=flat:raise ValueError("Unknown dispatched response contract")
        return saved
    return flat

def text_events(events):
    rows=[];active=None
    for e in events:
        k=e["kind"]
        if k=="v7_call_begin":
            active={"call_id":e["call_id"],"op":e["operation"],"start":e["step"],"args":e["arguments"],"evidence":[]}
            rows.append(active)
        elif active is not None and e.get("call_id")==active["call_id"]:
            if k in ("skill_receipt","v7_terminal_close"):
                active.update(values(e,"end_step step status reason macros_used macros_remaining macro_before macro_after command_issued"))
                if k=="v7_terminal_close":active["ended_by_simulator"]=True
                if e.get("placement"):active["support_search"]=values(e["placement"],"single_sites two_slot_found reserve_slot transport_started limit")
                ret=e.get("tool_return",e.get("result"))
                if isinstance(ret,dict):
                    active["return"]=values(ret,"state track_id status target_id first_id second_id next_survey_side one_site two_equal_sites distinct_sites")
                elif isinstance(ret,list):
                    active["options"]=[values(v,"choice rank source source_step rim_azimuth_deg contact_xyz landing_xy_m can_resume offset_on_bar_m") for v in ret[:3] if isinstance(v,dict)]
                else:active["return"]=ret
                active=None
            elif k=="carry_obstacle_witness":
                active["evidence"].append({"event":k,"fraction":e.get("fraction"),"step":e.get("step"),"points":[
                    values(v,"part pixel_uv") for v in e.get("points",[])],"pixels":"raw fixed camera; transmitted upright u = width - 1 - raw u"})
            elif k in ("motion_check","observation_gap","v7_survey","v7_carry_resume","v7_drawer_trial","v7_carry_detour","placement_trace","grip_recovery"):
                if k=="motion_check" and e.get("status") not in ("rejected","failed"):continue
                item={"event":k,**values(e,"step phase reason status reached unread requested_side moved new_registered_view floor_confirmed safe_to_open")}
                if "counts" in e:item["counts"]=values(e["counts"],"feasible occupied boundary")
                hist=active["evidence"]
                if not hist or item!=hist[-1]:hist.append(item)
    for row in rows:
        seq=row["evidence"]
        if len(seq)>5:
            witnesses=[e for e in seq if e.get("event")=="carry_obstacle_witness"]
            row["evidence"]=seq[:1]+witnesses[:1]+seq[-3:]
            row["evidence_omitted"]=len(seq)-len(row["evidence"])
    return rows

def brief(study,task):
    ids=PUBLIC[task]
    records=read_rows(study,ids)
    evidence=[];images={};assets=[]
    image_inputs=[]
    from archive_public import upright
    for j,eid in enumerate(ids,1):
        folder,res,events=records[eid];m=measure(res,events);slot=PUBLIC_NAMES[task][j-1]
        calls=text_events(events)
        evidence.append({"slot":slot,**compact_summary(m),"events":calls})
        failing=[v for v in calls if v["op"] in ("pick","place","open_drawer","advance_drawer","observe_container","look_closer") and v.get("status") not in (None,"ok")]
        terminal=next((v for v in reversed(calls) if v.get("ended_by_simulator")),None) if m["extended"] else None
        if not failing and not terminal:continue
        # Prefer a failed manipulation or survey over an initial missing identity.
        picked=terminal or next((v for v in reversed(failing) if v["op"] in ("place","pick","open_drawer","advance_drawer")),failing[-1])
        for tag,f in sorted(res.get("frames",{}).items(),key=lambda kv: (not kv[0].startswith("event-"),kv[0])):
            # If a failure frame is earlier within that same call, label both steps explicitly.
            step=f.get("step")
            same_call=f.get("call_id")==picked["call_id"] and picked["start"]<=step<=picked.get("end_step",picked.get("step",-1))
            exact=step==picked.get("end_step",picked.get("step",-1))
            if not (same_call or exact):continue
            if all(c in f.get("views",{}) for c in ("agentview","wrist")):
                image_inputs.append((slot,study,tag,f,picked["call_id"],picked.get("end_step",picked.get("step")),bool(terminal)))
                break
    failures=[v for v in image_inputs if not v[-1]];wins=[v for v in image_inputs if v[-1]]
    selected=(wins[:1]+failures[:1]) if wins and failures else image_inputs[:2]
    for slot,src,tag,f,call,end,terminal in selected:
        for cam in ("agentview","wrist"):
            raw=(src/f["views"][cam]).read_bytes()
            processed,rgbhash,(w,h)=upright(raw,f["artifact_sha256"][cam+".png"])
            name=f"{slot}-{cam}.png"
            images[name]=processed
            assets.append({"file":name,"sha256":sha256(processed).hexdigest(),"rgb_sha256":rgbhash,
                "source_sha256":sha256(raw).hexdigest(),"height":h,"width":w,
                "origins":[{"policy":"parent","slot":slot,"camera":cam,"step":f["step"],"call_id":call,
                            "image_step":f["step"],"event_step":end,"delta_steps":f["step"]-end,
                            "event_kind":"native_terminal" if terminal else "tool_return","frame_selection":tag}]})
    return evidence,images,assets

def metrics(before,after):
    # Never use held-out examples, IDs, or per-case regressions in the proposal generator.
    totals=[]
    for pop in (before,after):
        stages=[v for m in pop.values() for v in m["prefix"].values()]
        totals.append([sum(m["standard"] for m in pop.values()),sum(m["extended"] for m in pop.values()),
                      *[sum(v>=i for v in stages) for i in (5,4,3)]])
    lost=any(before[i]["standard"] and not after[i]["standard"] or before[i]["extended"] and not after[i]["extended"] for i in before)
    lost_steps=sum(max(0,max(2,stage)-max(2,after[i]["prefix"].get(t,0))) for i in before for t,stage in before[i]["prefix"].items())
    return {"before":totals[0],"after":totals[1],"lost_native":lost,
            "lost_matched_physical_steps":lost_steps,
            "noninferior":not lost and not lost_steps and all(a>=b for a,b in zip(totals[1],totals[0])),
            "strict_gain":any(a>b for a,b in zip(totals[1],totals[0]))}

def prior_feedback(root,previous):
    task=previous["task"];n=previous["round"];short=[]
    cohort=root/"runs"/f"r{n:02}-{task}"
    for slot,(_,result,events) in zip(PUBLIC_NAMES[task],read_rows(cohort,PUBLIC[task]).values()):
        calls=text_events(events)
        physical=[c for c in calls if c["op"] in ("pick","place","recover_payload","open_drawer","advance_drawer")]
        # Retain the relevant failure and closest real action, even for a rejected candidate.
        focus=next((c for c in physical if c.get("status") not in ("ok","environment_ended_before_tool_return")),None)
        last=physical[-1] if physical else None
        selected=[c for c in (focus,last) if c is not None]
        if len(selected)==2 and selected[0] is selected[1]:selected.pop()
        short.append({"slot":slot,"lift":measure(result,events)["object_test_lifts"],"actions":selected})
    return {**previous["public_learning"],"candidate_public_physical_trace":short}

def execute(n,task):
    _,common=boot.setup()
    from capture_repair import install as install_photo_adapter
    install_photo_adapter()
    from contract_v6 import FIELDS,STAGES
    from evolution_v3 import candidate,sha
    from parser_v6 import candidate as review_candidate
    from rsi_store_v2 import Ledger
    from contextlib import closing
    from pilot_v7 import OLD
    root=boot.V7;folder=root/"model"/f"round-{n:02}"
    frozen=json.loads((root/"runs/frozen-robot.json").read_bytes())
    if any(sha256((boot.HERE/f).read_bytes()).hexdigest()!=digest for f,digest in frozen.items()):
        raise RuntimeError("Source differs from the baseline robot or public tool manual")
    gate=json.loads((root/"results/agent-gate.json").read_bytes())
    if not gate["approved"] or gate["tasks"][n-1]!=task:raise ValueError("Missing prospective task release")
    previous=[json.loads((root/"results"/f"round-{i:02}.json").read_bytes()) for i in range(1,n)]
    parent_model=root/"model/agent.json";public_study=root/"runs/agent-public";validation_ref=root/"runs"/("control-"+task)
    closed=[r for r in previous if r["task"]==task]
    promoted=[r for r in closed if r["promoted"]]
    if promoted:
        last=promoted[-1]["round"];parent_model=root/"model"/f"round-{last:02}"/"bindings.json"
        public_study=validation_ref=root/"runs"/f"r{last:02}-{task}"
    with closing(Ledger(OLD,readonly=True)) as db:
        held=db.get_state()["plan"]["validation"][task][:3]
    original=json.loads(parent_model.read_bytes());parent=original[task]
    evidence,images,assets=brief(public_study,task)
    rawtasks=json.loads((common/"sources/libero-rsi-bench/protocol/tasks_manifest.json").read_bytes())["tasks"]
    body={"purpose":"Modify one executable public task policy. Use the public cases to distinguish where a call stopped and what physical choice can change that constraint. Keep existing official completions.",
          "task":{"key":task,**values(rawtasks[task+"_t0"],"instruction standard_steps extended_steps max_macro_turns")},
          "parent_sha256":sha(parent["task"]),"parent_source":parent["task"],"helper_sha256":sha(parent["helper"]),"helper":parent["helper"],
          "public_cases":evidence,"prior_public_attempts":[prior_feedback(root,r) for r in closed],
          "attachment_index":assets,"manual":manual(),"stage_meaning":STAGES,"response_contract":response_instructions(folder,FIELDS),
          "feedback":"Distinguish confirmed motion, a rejected plan and a missing observation. Use independent evidence for each named target. Return one precise executable change and a falsifiable prediction. Do not write conditions on episode or slot. Include only allowed JSON fields."}
    from cloud_v6 import wire,write_once
    write_once(folder/"prompt.txt",wire(body,images,assets)[0].encode())
    # The cloud sees the already constructed public packet. The GPU can evaluate
    # the three independent control starts while waiting for the provider.
    with ThreadPoolExecutor(max_workers=1) as pool:
        api=pool.submit(send,folder,body,images,assets)
        if validation_ref.name=="control-"+task:
            run("control-"+task,held,root/"model/agent.json")
        answer=api.result()
    if answer["finish_reason"]!="stop":raise ValueError("Incomplete model edit")
    text,extraction=proposal_text(answer["text"])
    if extraction:write(folder/"transport-envelope.json",extraction)
    text,metadata=metadata_text(text)
    if metadata:write(folder/"metadata-layout.json",metadata)
    new,diff,notes=review_candidate(parent,text,task,{},candidate)
    bindings=deepcopy(original);bindings[task]=new
    write(folder/"bindings.json",bindings)
    from cloud_v6 import write_once
    write_once(folder/"change.diff",diff.encode())
    label=f"r{n:02}-{task}";cohort=root/"runs"/label
    run(label,PUBLIC[task]+held,folder/"bindings.json")
    before=overview(public_study,PUBLIC[task]);after=overview(cohort,PUBLIC[task])
    vp=overview(validation_ref,held);vc=overview(cohort,held)
    public_metric=metrics(before,after);hold_metric=metrics(vp,vc)
    native_gain=any(m["after"][i]>m["before"][i] for m in (public_metric,hold_metric) for i in (0,1))
    held_progress=any(hold_metric["after"][i]>hold_metric["before"][i] for i in (2,3,4))
    promote=public_metric["noninferior"] and hold_metric["noninferior"] and (native_gain or held_progress)
    parsed=json.loads(text);parsed=parsed.get("reply",parsed)
    feedback={"hypothesis":parsed.get("hypothesis"),"patch":diff,
              "public_matched_changes":[{"slot":PUBLIC_NAMES[task][i],**screen(before[e],after[e])} for i,e in enumerate(PUBLIC[task])]}
    data={"round":n,"task":task,"public":public_metric,"holdout":hold_metric,"promoted":promote,
          "metrics_order":["native_standard","native_extended","S5","S4","S3"],"public_learning":feedback,
          "source_sha256":sha(new["task"]),"wire_sha256":answer["wire_sha256"],"public_cases":{e:compact_summary(m) for e,m in after.items()}}
    write(root/"results"/f"round-{n:02}.json",data)
    print(f"round {n}: {task}, promoted={promote}, public {public_metric}, holdout {hold_metric}",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("round",type=int,choices=(1,2,3));p.add_argument("task",choices=PUBLIC)
    a=p.parse_args();execute(a.round,a.task)
