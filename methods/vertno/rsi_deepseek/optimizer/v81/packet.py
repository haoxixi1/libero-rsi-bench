"""Convert native outcomes, measured actions and registered images into a compact model packet."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from study import ROOT, read, digest, write, read_rows, execution
from archive_public import upright
from model import manual
from cloud_v6 import write_once

LIMIT={"long":25,"goal":15}
OBJECTIVE={"long":"Put both the alphabet soup and the tomato sauce in the basket.","goal":"Open the middle drawer of the cabinet."}

def short(value):
    if isinstance(value,float):return round(value,4)
    if isinstance(value,list):return list(map(short,value))
    if isinstance(value,dict):return {k:short(v) for k,v in value.items()}
    return value

def compact(x):
    return json.dumps(short(x),ensure_ascii=False,separators=(",",":"),allow_nan=False)

def obs(folder,eid):
    record=read_rows(folder,[eid])[eid]
    row=execution(folder,{eid:record})[eid]
    events=record[2];folder=record[0];begin={e["call_id"]:e for e in events if e["kind"]=="v7_call_begin"}
    initial=next((e for e in events if e["kind"]=="camera_candidates" and e.get("source_camera")=="agentview"),{})
    row["initial_candidates"]={"step":initial.get("source_step"),"observed":[
        {k:b.get(k) for k in ("id","label","score","bbox")} for b in initial.get("boxes",[])[:12]]}
    row["wrist_readings"]=[]
    by_id={c["call_id"]:c for c in row["tool_calls"]}
    for event in events:
        cid=event.get("call_id");c=by_id.get(cid)
        if not c:continue
        if event["kind"]=="instance_inspection":
            c["inspection"]={k:event.get(k) for k in ("side","status","reason")}
        if event["kind"]=="inspection_reading":
            for wrist_id,value in event.get("evidence",{}).get("readings",{}).items():
                row["wrist_readings"].append({"call":cid,"step":event["step"],"requested":event.get("query"),
                    "candidate":event.get("track_id"),"wrist_id":wrist_id,"product":value.get("product"),
                    "visible_words":value.get("visible_words"),"ocr":[v.get("text") for v in value.get("ocr",[]) if isinstance(v,dict)],
                    "reason":value.get("reason")})
        if event["kind"]=="skill_receipt":
            value=event.get("tool_return")
            if c["operation"]=="read_package" and isinstance(value,dict):
                c["reading"]={k:value.get(k) for k in ("id","verified","matched_query","ocr_text","macros_used","reason")}
            if c["operation"]=="detect_3d" and isinstance(value,list):
                c["choices"]=[{k:v.get(k) for k in ("id","label","score","verified_product","center_xyz","middle_handle","front_normal_xy") if k in v} for v in value if isinstance(v,dict)]
        if event["kind"]=="motion_check":
            c.setdefault("reached",[]).append([event.get("phase"),event.get("step"),event.get("status")])
    for c in by_id.values():
        c["start_step"]=begin.get(c["call_id"],{}).get("step",c.get("start_step"))
        c["macros_used"]=c.get("macro_after",0)-c.get("macro_before",0)
        # Nested passive calls can end after a native success. Keep the original end-step receipt.
    return row, folder

def facts(row):
    actions=row["tool_calls"]
    reads=Counter(("verified" if c.get("reading",{}).get("verified") else "unverified") for c in actions if c["operation"]=="read_package")
    identities=[{k:v[k] for k in ("query","id","step","words")} for v in row["identified_packages"]]
    motions=[(c["operation"],phase,step) for c in actions for phase,step,status in c.get("reached",[]) if status=="arrived"]
    residuals=[r for c in actions for r in c.get("motion_residuals",[])]
    def count(op):return sum(c["operation"]==op for c in actions)
    return {"standard":row["standard"],"extended":row["extended"],"steps":row["steps"],"success_step":row["official_success_step"],
        "macros":row["macros"],"last_call_step":actions[-1]["step"] if actions else None,
        "verified_products":identities,"reading_counts":dict(reads),"wrist_readings":row["wrist_readings"],"pick_calls":count("pick")+count("pick_at"),
        "positive_pick_returns":sum(c["operation"]=="pick" and c.get("returned") is True for c in actions),
        "release_commands":sum(c.get("phase")=="release" for c in row["command_trace"]),
        "positive_place_returns":sum(c["operation"]=="place" and c.get("returned") is True for c in actions),
        "drawer_close_reached":any(p=="drawer_close" for _,p,_ in motions),
        "drawer_pull_segments_reached":sum(p=="drawer_pull" for _,p,_ in motions),
        "last_residual":residuals[-1] if residuals else None,
        "active_calls":[[c["operation"], c["macros_used"], c["status"]] for c in actions if c["macros_used"] or c["operation"] in ("open_drawer","pull_linear","pick","place")],
        "policy_error":row["policy_error"],"service_errors":row["provider_errors"]}

def line(f,task):
    ids=",".join(v["query"] for v in f["verified_products"]) or "none confirmed"
    r=f["last_residual"]
    stage=(f"{r['phase']} error {r['position_error_mm']} mm" if r else "no failed servo receipt")
    detail=(f"labels {ids}; picks {f['pick_calls']}; release commands {f['release_commands']}" if task=="long"
            else f"close reached {f['drawer_close_reached']}; pulls reached {f['drawer_pull_segments_reached']}; {stage}")
    return f"{int(f['standard'])}/{int(f['extended'])} | {f['steps']} | {f['macros']}/{LIMIT[task]} | {f['last_call_step']} | {detail}"

def describe_actions(row):
    lines=[]
    for c in row["tool_calls"]:
        args=c.get("arguments",{})
        val=c.get("reading",c.get("returned"))
        if isinstance(val,dict):val={k:v for k,v in val.items() if k in ("ok","verified","matched_query","id","ocr_text","macros_used","state","reason","issued","residual_m","angle_rad","macros_remaining","status","track_id")}
        if isinstance(val,list):val=val[:6]
        l=f"- call {c['call_id']} step {c.get('start_step')}→{c['step']}, macros {c['macro_before']}→{c['macro_after']}: {c['operation']}({compact(args)}) => {c['status']}"
        if c["operation"]=="read_package":
            l+=f"; requested side {args.get('side','auto')}; reading {compact(val)}"
        elif c["operation"]=="detect_3d":
            l+=f"; observed {compact(c.get('choices',[]))}"
        elif val is not None:l+="; returned "+compact(val)
        if c.get("reason") and c['status'] not in ("ok","environment_ended_before_tool_return"):l+="; "+str(c["reason"])[:230]
        if c.get("inspection"):l+="; measured inspection "+compact(c["inspection"])
        if c.get("reached"):l+="; physical phase/step/status "+compact(c["reached"])
        lines.append(l)
        for m in c.get("motion_residuals",[]):
            lines.append("  · "+compact({k:m.get(k) for k in ("phase","step","target_world_m","actual_world_m","position_error_mm","rotation_error_rad","jaw_opening_mm")}))
    return lines

def attach(folder,slot,images,inventory):
    p=folder/"feedback-frames/action/frame.json"
    if not p.is_file():return "No synchronized action frame available."
    f=read(p);meta=f["event"]
    for camera,v in f["images"].items():
        raw=(p.parent/v["file"]).read_bytes()
        data,rgb,(w,h)=upright(raw,v["sha256"])
        name=f"{slot}-{camera}.png"
        images[name]=data
        inventory.append({"file":name,"sha256":sha256(data).hexdigest(),"rgb_sha256":rgb,"width":w,"height":h,
            "origins":[{"policy":"parent","slot":slot,"step":f["step"],"camera":camera,"call_id":meta.get("call_id")}]})
    return f"Paired fixed/wrist photographs at actual step {f['step']}, call {meta.get('call_id')}, recorded event {compact(meta)}."

def actual_manual():
    m=manual()
    m["python"]+=" Put helper def statements only at module top level, outside run. No nested def, no while, no set literals, no list.extend, no str.format. Use only allowed methods; helper names must not start with a double underscore."
    m["observations"].pop("look_closer(query,exclude=())")
    m["observations"]["look_closer(query,exclude=(),side='auto')"]="Actual active wrist OCR for named products. side is auto, left or right; explicit sides alter the first viewing direction (+45 or -45 degrees) and any further available viewpoints. exclude is a sequence of prior object IDs. Empty hand required. A remembered identity may return without motion. Unreachable/ambiguous observations return None. A new side does not guarantee a reading. Check remaining macros and robot state."
    m["observations"]["read_package(cand_id=None,query=None,side='auto')"]="Returns verified,id,matched_query,ocr_text,macros_used. With a specified cand_id and named product the frozen implementation can confirm an already identified product, but its per-candidate inspection rejects named products before moving; left/right cannot force the camera along this path. Without a cand_id it falls back to look_closer(query) in AUTO mode. status=ok on any read means the function returned, not that a label was read; use verified. Text may be null even for a known identity."
    m["observations"]["detect_3d(query,camera='agentview')"]+=" On fitted fixed-view handle/cabinet detections middle_handle is a boolean. The marked handle row's center_xyz is the 3-D point, front_normal_xy the outward 2-D direction. Missing fit means these fields can be absent."
    m["observations"]["propose_grasps(obj_or_xyz,kind='auto')"]+=" For the measured middle handle, kind='handle' can return grasp_xyz, rot_aa and outward_xy. It returns [] if the part or unique cabinet fit is missing. pull_linear expects desired hand contact position and outward direction; it will approach, close and pull on its own."
    m["composed"]["place(track_id,container_id,avoid=(),reserve_slot=False,clearance_m=.09,drop_gap_m=.04)"]+=" Its release opens the hand and clears carried ownership. Another object can then be observed or picked if budget remains. A tool's successful release does not certify official basket placement."
    return m

def packet(task,round_id,parent,locations,history):
    ids=read(ROOT/"results/training.json")[task]["ids"]
    if set(ids)!=set(locations):raise ValueError("Training examples differ from registration")
    examples=[obs(ROOT/"runs"/locations[e],e) for e in ids]
    allfacts=[facts(r) for r,_folder in examples]
    fail=[i for i,f in enumerate(allfacts) if not f["standard"]]
    win=[i for i,f in enumerate(allfacts) if f["standard"]]
    detailed=fail[:2]+win[:1] if fail else win[:1]
    images={};inventory=[]
    sections=[f"# Improve one simulated robot policy, revision {round_id}",OBJECTIVE[task],
        "Write one generally applicable replacement using only the documented public tools. Only the task program can change. No episode IDs, fixed world targets, hidden state, demonstrations, or changes to scoring. Both candidate and fixed policy share the same robot.",
        "## Training examples (anonymous, same four starts across revisions)","case | standard/extended wins | simulator steps | macros used/allowed | last tool step | observed evidence"]
    sections.extend(f"T{i+1} | "+line(f,task) for i,f in enumerate(allfacts))
    sections+=["## Interpret the observations",
        "Native standard success is decisive. A trial may idle to the extended horizon after code returned; last tool step and used macros reveal that. Receipt status describes tool transport or physical motion; verification, contact, release and official task success are distinct. Positions are world metres, servo residuals millimetres, orientations axis-angle radians. An empty argument object uses documented defaults. A native success may end a skill before it returns.",
        "## Current executable program","\x60\x60\x60python", parent,"\x60\x60\x60","## Public evidence near the decisive calls"]
    for i in detailed:
        row,folder=examples[i];slot=f"T{i+1}";f=allfacts[i]
        sections += [f"### {slot} ({'success control' if f['standard'] else 'failure'})",
          attach(folder,slot,images,inventory),"First fixed-camera candidate list (object class only): "+compact(row["initial_candidates"]),
          "Verified identity evidence: "+compact(f["verified_products"]),"Registered wrist OCR/visible text attempts: "+compact(row["wrist_readings"])]
        sections+=describe_actions(row)
    if history:
        sections+=["## Previous change on this task, round "+str(history["round"]),"Working parent selection: "+history["decision"],
            "Original hypothesis and prediction: "+compact(history["prediction"]),
            "The diff below was actually run unless explicitly marked static rejection. Compare what changed on each disclosed training case before proposing anything further.",
            "\x60\x60\x60diff",history["diff"],"\x60\x60\x60"]
        for case,entry in history["training"].items():
            sections += [case+" before: "+compact(entry["before"]),case+" after: "+compact(entry["after"])]
    sections+=["## Real tool manual"]
    for group,desc in actual_manual().items():
        sections.append("### "+group)
        if isinstance(desc,str):sections.append(desc)
        else:sections.extend("- "+key+" — "+value for key,value in desc.items())
    sections+=["## Response",
      "Diagnose the first unsupported assumption or physical failure using case/call evidence. Preserve behaviors that already succeed. Choose a change possible with the listed perception, high-level actions and low-level motion; account for the macro budget and uncertain measurements. State a falsifiable prediction: what observable outcome or motion will differ if your change works? A routine repeated call without a new observation or action may have no effect. All strategy choices are yours.",
      "Return one JSON object with diagnosis, hypothesis, prediction, and source. source must be a complete Python module defining run(api, skills, task_meta). No markdown around the returned JSON."]
    text="\n".join(sections)
    if any(e in text for e in read(ROOT/"results/precommit.json")["old_panel_excluded"]) or "dev_" in text:
        raise ValueError("Identifiable episode leaked into prompt")
    return text,images,inventory,allfacts

def send(folder,markdown,images,index):
    import cloud_v6, prompt_v6, deepseek_v2
    from study import COMMON
    ordinary=prompt_v6.render
    def render(body):
        return body["markdown"] if body.get("study")=="V8.1-rsi" else ordinary(body)
    prompt_v6.render=render
    try:
        for key,raw in images.items():write_once(folder/"images"/key,raw)
        body={"format":"v6-structured","study":"V8.1-rsi","markdown":markdown,"attachment_index":index}
        return cloud_v6.complete(folder,body,images,index,deepseek_v2,ROOT/"private/deepseek.key",COMMON/"tools/agent_rsi")
    finally:prompt_v6.render=ordinary
