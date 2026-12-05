"""Bind active observations to the same public starts, model and recorded image evidence."""
from hashlib import sha256
import json
from pathlib import Path

from preflight_lock import BACKEND, INDEX_SHA, SCHEMA, STARTS, canonical, check_runtime, passed_checks
from process_eval import PASS, identify, vector

ACTIVE_SCHEMA = "air5023-sam31-preflight-static-and-active-v1"
REQUIRED = {"object": ("basket","alphabet soup"), "long": ("basket","alphabet soup","tomato sauce")}


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture_claims(event):
    """Map the identity measurement back to the particular model reply that supplied each observation."""
    claims={}
    end=event["step"]; fixed=event["track_id"]; query=event["query"]; camera=event["source_camera"]
    evidence=event["evidence"]

    def add(cam,step,tid,match,asked=None,readings=None):
        if (cam not in ("wrist","agentview") or type(step) is not int or not 0<=step<=end
                or not isinstance(tid,str) or not tid):
            raise ValueError("Invalid camera, observation time or instance ID")
        claim={"id":tid,"match":match,"asked":asked,"readings":readings}
        frame=claims.setdefault((cam,step),[])
        if claim not in frame:frame.append(claim)

    def text(cam,step,tid,asked,readings,match):
        original=readings[tid]
        read_step=original["observed_step"]
        if original.get("observed_view")!=cam or type(read_step) is not int or not 0<=read_step<=step:
            raise ValueError("Package text must identify its original camera and time")
        add(cam,step,tid,match,asked,readings)
        if read_step!=step:
            # The provider may reuse a stationary appearance. Retain the actual earlier read too.
            add(cam,read_step,tid,"fragment",None,{tid:original})

    if query=="basket":
        add(camera,end,fixed,"selected",query)
    elif "views" in evidence:
        for sighting in evidence["views"]:
            if camera!="agentview" or sighting.get("wrist_source_camera")!="wrist":
                raise ValueError("A wrist-to-fixed association needs both original cameras")
            step=sighting["wrist_source_step"]
            add(camera,step,fixed,"instance")
            text("wrist",step,sighting["wrist_id"],query,sighting["readings"],"fragment")
    elif "wrist_evidence" in evidence:
        if camera!="agentview" or evidence.get("wrist_source_camera")!="wrist":
            raise ValueError("A wrist-to-fixed association needs both original cameras")
        step=evidence["wrist_source_step"]
        add(camera,end,fixed,"instance")
        add(camera,step,fixed,"instance")
        incidental=evidence.get("observed_while_querying")
        text("wrist",step,evidence["wrist_id"],incidental or query,
             evidence["wrist_evidence"]["readings"],"incidental" if incidental else "selected")
    else:
        text(camera,end,fixed,query,evidence["readings"],"selected")
    return claims


def matching_capture(saved,claim):
    reply=saved["result"];tid=claim["id"];asked=claim["asked"]
    if sum(item.get("id")==tid for item in reply.get("instances",[]))!=1:return False
    if claim["match"]=="instance":return True
    for query in saved.get("queries",[]):
        if asked is not None and query!=asked:continue
        decision=reply.get("labels",{}).get(query) or {}
        if claim["match"]=="selected" and (decision.get("status")!="accepted" or decision.get("id")!=tid):continue
        evidence=decision.get("evidence") or {}
        if claim["readings"] is None:
            if query=="basket" and evidence.get("reason")=="unique_category":return True
            continue
        readings=evidence.get("readings") or {}
        if claim["match"]=="fragment":
            if tid in readings and readings[tid]==claim["readings"].get(tid):return True
        elif readings==claim["readings"]:return True
    return False


def visual_index(path,fingerprint):
    index={}
    for file in sorted(path.glob("visual-*.json")):
        data=file.read_bytes();saved=json.loads(data);reply=saved["result"]
        cam=saved.get("view");step=saved.get("step")
        if (cam not in ("agentview","wrist") or type(step) is not int or step<0 or reply.get("view")!=cam
                or type(reply.get("step")) is not int or reply["step"]!=step or reply.get("shape_hw")!=[256,256]
                or reply.get("provider_fingerprint")!=fingerprint):
            raise ValueError("Active visual response disagrees with its capture, grid or provider")
        index.setdefault((cam,step),[]).append((saved,sha256(data).hexdigest()))
    if not index:raise ValueError("Missing active observations from the selected provider")
    return index


def valid_identity(event):
    if (event.get("kind")!="identity" or type(event.get("step")) is not int
            or type(event.get("source_step")) is not int or event["source_step"]!=event["step"]
            or event.get("source_camera") not in ("agentview","wrist")):
        return False
    try:
        capture_claims(event)
    except (AttributeError,KeyError,TypeError,ValueError):
        return False
    if event.get("query")=="basket":
        tid=event.get("track_id")
        return (bool(tid) and event.get("candidate_ids",[]).count(tid)==1
                and vector(event.get("center_xyz"),3) is not None
                and (event.get("evidence") or {}).get("reason")=="unique_category")
    return identify(event)==PASS


def active_case(path,episode,task,fingerprint):
    result=load(path/"result.json"); native=result["official"];commands=load(path/"commands.json")
    if (native.get("episode_id")!=episode or native.get("split")!="dev" or native.get("task_key")!=task+"_t0"
            or result.get("error") or result.get("policy_error") or result["process"].get("provider_errors")
            or result["process"].get("issues") or len(commands)!=native.get("macro_turns")
            or not 0<=len(commands)<=(25 if task=="long" else 15)):
        raise ValueError("Incomplete or invalid native engineering episode: "+episode)
    saved=visual_index(path,fingerprint)
    found={}
    for line in (path/"measurements.jsonl").read_text(encoding="utf-8").splitlines():
        event=json.loads(line);query=event.get("query")
        if query not in REQUIRED[task] or query in found or not valid_identity(event):continue
        views=[]
        for (cam,step),claims in sorted(capture_claims(event).items()):
            folder=path/"public"/("s%04d"%step);frame=folder/(cam+".png")
            if not frame.is_file() or load(folder/"robot.json")["step"]!=step:
                raise ValueError("Missing the actual same-camera capture for "+episode)
            sources={}
            for claim in claims:
                source=next((digest_ for record,digest_ in saved.get((cam,step),[]) if matching_capture(record,claim)),None)
                if source is None:
                    raise ValueError(f"No matching model reply for {episode}, {query}, {cam} step {step}, ID {claim['id']}")
                sources[sha256(canonical(claim)).hexdigest()]=source
            views.append({"camera":cam,"step":step,"png_sha256":digest(frame),"geometry_sha256":digest(folder/"geometry.npz"),
                          "visual_sources":sources})
        found[query]={"event":event,"views":views}
    case={"episode_id":episode,"task":task,"macro_steps":[row["step"] for row in commands],
            "native":{k:native.get(k) for k in ("episode_id","split","task_key","macro_turns","steps_taken",
                                                  "success_1_0x","success_1_5x")},"observed":found,
            "measurements_sha256":digest(path/"measurements.jsonl"),"commands_sha256":digest(path/"commands.json"),
            "native_result_sha256":digest(path/"result.json")}
    if not case_provenance(case,task):
        raise ValueError("Invalid per-start native record or observation evidence: "+episode)
    return case


def valid_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def case_provenance(case,task):
    native=case.get("native",{});commands=case.get("macro_steps")
    if (case.get("episode_id") not in STARTS[task] or case.get("task")!=task or native.get("split")!="dev"
            or native.get("episode_id")!=case["episode_id"] or native.get("task_key")!=task+"_t0"
            or not isinstance(commands,list) or not 0<=len(commands)<=(25 if task=="long" else 15)
            or type(native.get("steps_taken")) is not int or native["steps_taken"]<0
            or type(native.get("macro_turns")) is not int
            or any(type(native.get(k)) is not bool for k in ("success_1_0x","success_1_5x"))
            or len(commands)!=native["macro_turns"] or any(type(s) is not int or not 0<=s<native["steps_taken"] for s in commands)
            or sorted(set(commands))!=commands or not isinstance(case.get("observed"),dict)
            or not all(valid_digest(case.get(k)) for k in ("measurements_sha256","commands_sha256","native_result_sha256"))):
        return False
    for query,data in case["observed"].items():
        if not isinstance(data,dict) or not isinstance(data.get("event"),dict):return False
        event=data["event"]
        if (query not in REQUIRED[task] or not valid_identity(event) or event.get("query")!=query
                or event["step"]>native["steps_taken"]):return False
        required=capture_claims(event)
        views=data.get("views",[])
        if not isinstance(views,list) or len(views)!=len(required):return False
        seen=set()
        for v in views:
            key=(v.get("camera"),v.get("step"))
            if type(key[1]) is not int or key not in required or key in seen:return False
            seen.add(key)
            for field in ("png_sha256","geometry_sha256"):
                if not valid_digest(v.get(field)):return False
            sources=v.get("visual_sources")
            if (not isinstance(sources,dict) or set(sources)!={sha256(canonical(claim)).hexdigest() for claim in required[key]}
                    or not all(valid_digest(value) for value in sources.values())):return False
    return True


def checked_active(case,task):
    if not case_provenance(case,task) or not all(q in case["observed"] for q in REQUIRED[task]):return False
    events=[case["observed"][q]["event"] for q in REQUIRED[task]]
    return (len({e["track_id"] for e in events})==len(events)
            and any(s<max(e["step"] for e in events) for s in case["macro_steps"]))


def measured_checks(report,runtime):
    check_runtime(runtime)
    raw=report["static"]
    checks=passed_checks(raw.get("cases",{}),raw.get("gpu",{}))
    if (raw.get("schema")!=SCHEMA or raw.get("frame_index_sha256")!=INDEX_SHA or raw.get("backend")!=BACKEND
            or raw.get("provider_fingerprint")!=runtime["provider_fingerprint"] or raw.get("error")
            or raw.get("runtime_sha256")!=sha256(canonical(runtime)).hexdigest()
            or checks!=raw.get("checks") or raw.get("passed")!=all(checks.values())):
        raise ValueError("The complete original static preflight must match this exact runtime and be preserved")
    if sha256(canonical(raw)).hexdigest()!=report.get("static_sha256"):
        raise ValueError("The static preflight digest changed")
    active=report["active"]
    if (report.get("schema")!=ACTIVE_SCHEMA or active.get("provider_fingerprint")!=raw["provider_fingerprint"]
            or not isinstance(active.get("sources_sha256"),str)
            or active["sources_sha256"]!=skill_source_hash() or active.get("paid_calls")!=0
            or active.get("registered_starts")!={k:list(v) for k,v in STARTS.items()}):
        raise ValueError("Engineering cases, policy or provider changed")
    effective=dict(checks)
    for task in REQUIRED:
        cases=active["cases"].get(task,[])
        if [c.get("episode_id") for c in cases]!=list(STARTS[task]) or not all(case_provenance(c,task) for c in cases):
            raise ValueError("Both original active starts must be recorded")
        effective[task+"_core"]=checks[task+"_core"] or any(checked_active(c,task) for c in cases)
    if effective!=report.get("effective_checks") or report.get("passed") is not all(effective.values()):
        raise ValueError("Reported strict visual checks disagree with the actual observations")
    return effective


def check_combined(report,runtime):
    if not all(measured_checks(report,runtime).values()):
        raise ValueError("Static plus independently observed active package evidence is incomplete")


def skill_source_hash():
    base=Path(__file__).resolve().parent
    names=("skills_v2.py","skill_interface.py","inspection_geometry.py","process_eval.py","package_evidence.py",
           "providers/grasp_geometry.py","providers/vision_geometry.py","providers/identity.py","panda_self_depth.py","contracts.py","preflight_lock.py","active_preflight.py","policy_v2.py",
           "task_object.py","task_long.py","task_goal.py","task_spatial.py","study_freeze.py","physical_milestones.py")
    return sha256(canonical({n:digest(base/n) for n in names})).hexdigest()


def combine(static_path,runtime_path,engineering):
    raw,runtime=load(static_path),load(runtime_path)
    summary=load(engineering/"summary.json");fp=runtime["provider_fingerprint"]
    if (set(summary["cases"])!={eid for group in STARTS.values() for eid in group}
            or summary.get("provider_fingerprint")!=fp
            or summary.get("deepseek_generations")!=0 or summary.get("formal_episode_delta")!=0
            or summary.get("sources_sha256")!=skill_source_hash()):
        raise ValueError("The eight engineering cases must come from this exact candidate")
    cases={t:[active_case(engineering/summary["cases"][eid]["folder"],eid,t,fp) for eid in STARTS[t]] for t in REQUIRED}
    effective=dict(raw["checks"])
    for t,rows in cases.items():
        effective[t+"_core"]=effective[t+"_core"] or any(checked_active(c,t) for c in rows)
    report={"schema":ACTIVE_SCHEMA,"static":raw,"static_sha256":sha256(canonical(raw)).hexdigest(),
            "active":{"provider_fingerprint":fp,"paid_calls":0,"sources_sha256":skill_source_hash(),
                      "registered_starts":{k:list(v) for k,v in STARTS.items()},"cases":cases},
            "effective_checks":effective,"passed":all(effective.values())}
    if report["passed"]:check_combined(report,runtime)
    return report
