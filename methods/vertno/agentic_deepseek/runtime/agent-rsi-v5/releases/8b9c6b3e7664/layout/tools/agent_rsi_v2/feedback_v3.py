"""Build the V3 request only after checking V2's authenticated public-image exports."""
import json
from pathlib import Path
from deepseek_v2 import API, BUDGET, STAGES, capture_panels, patch_input, wire_payload
from evolution_v3 import canonical, sha


NEW_API={
 "observe_container(container_id, side='center')":"Active wrist observation of basket. side is center, near, far, left, or right. Uses checked movement, often 1–3 macro turns; can observe before grasp. Returns measured floor bool; see last_status and container_report for coverage.",
 "container_report(container_id, track_id=None)":"Zero actions. Returns status, seen_floor, measured payload radius, view count, and rejection counts edge/support/obstacle/occupied/feasible when radius is available. Counts do not score physical progress.",
 "carry_segment(track_id, container_id, segment='over', clearance_m=0.05)":"With a verified grasp, carry along a checked route. segment lift or over, clearance .025–.08 m. Recheck after every macro. Does not release the gripper.",
 "helper(action, track_id=None, container_id=None)":"Invoke the task's explicitly bound policy helper. Helper has the same run signature; task_meta carries helper_action/helper_target/helper_destination. Uses only these public skill operations; all actual moves and jaw commands count."
}
PATCH_RULES=("One code proposal per round. Contrast two plausible explanations in short reflection fields. Choose one, name an observable prediction, then patch the branch that can actually affect it. "
             "A failed call can cost zero actions. Trace facts from measured public observations; distinguish a proposed explanation from a measured consequence. "
             "Use only named public robot functions. No simulation internals, start IDs or private truth. "
             "Retain working official completions. A visual ID or approach is not physical manipulation; prioritize verified grip, movement and release. "
             "Write strictly valid JSON. Optional diagnosis text is stored separately and does not gate a valid edit.")
HELPER_FORMAT={"base_sha256":"current helper hash","source":"complete new helper module with def run(api, skills, task_meta)"}


def short_failure(x):
    x=x if isinstance(x,dict) else {}
    return {k:x[k] for k in ("query","stage","state","step","kind","reason") if x.get(k) is not None}


def short_call(row):
    kept={k:row[k] for k in ("operation","status","reason","query","start_step","end_step","macros_used","macros_remaining","arguments") if row.get(k) not in (None,{})}
    m=row.get("last_motion") or {}
    kept["last_motion"]={k:m[k] for k in ("phase","status","reason","residual_m","eef_xyz","goal_xyz","ik_checked","path_clear") if m.get(k) is not None}
    checks=row.get("checks") or []
    keys=("kind","phase","reason","status","path_clear","ik_checked","exclusions","requested_rank")
    kept["last_checks"]=[{k:v[k] for k in keys if v.get(k) is not None} for v in checks[-2:]]
    if row.get("placement_trace"):kept["branch_evidence"]=row["placement_trace"]
    elif checks and checks[-1].get("phase")=="enumerate" and row.get("macros_used")==0:
        kept["parameter_use"]={"observed":"candidate enumeration; no arm motion","not_reached":["lift distance","release parameters"]}
    return kept


def compact(packet_path,helper,offered,history):
    # This checks probe roles, parent source, original image hashes, panels and numbered box geometry before slicing the text.
    body,images,parent=patch_input(Path(packet_path))
    f=body["feedback"]
    probes=[]
    for row in f["per_probe"]:
        calls=row["operation_trace"]["calls"]
        probes.append({"slot":row["slot"],"official":row["success"],"stage_units":row["progress"],"macros":row["macro"],
                       "first_unresolved":short_failure(row.get("blocking_failure")),
                       "last_call":short_call(calls[-1]) if calls else None})
    cases=[]
    for ex in f["examples"]:
        calls=ex["operation_trace"]["calls"]
        significant=[i for i,c in enumerate(calls) if c["operation"] in ("place","pick","open_drawer","observe_container","carry_segment")]
        positions=sorted(set(([0] if calls else [])+significant[-4:]+([len(calls)-1] if calls else [])))
        measurements=[]
        for event in ex["nearby_public_measurements"]:
            if event.get("kind") not in ("identity","inspection_reading","contact","lift","delivery","release","settled","drawer_motion","motion_check"):continue
            keys=("kind","query","step","reason","status","source_camera","eef_xyz","goal_xyz","residual_m","object_before_xyz",
                  "object_after_xyz","opening_m","bottom_gap_interval_m","wrist_before_open","safe_to_open","travel_m")
            measurements.append({k:event[k] for k in keys if event.get(k) is not None})
        cases.append({"slot":ex["slot"],"stages":ex["process"],"first_unresolved":short_failure(ex["blocking_failure"]),
                      "measured_calls":[short_call(calls[i]) for i in positions],"measurements":measurements[-6:],
                      "image_window":ex.get("evidence_window"),"pictures":[x["file"] for x in ex["images"]],
                      "unmeasured":"No public receipt establishes a cause beyond the last recorded branch."})
    assets=[]
    for asset in f["attachments"]:
        out={k:asset[k] for k in ("file","camera","step","width","height","when","layout","sha256") if k in asset}
        frames=[]
        for panel in capture_panels(asset):
            boxes={}
            for ex in f["examples"]:
                for event in ex["nearby_public_measurements"]:
                    for box in event.get("image_boxes",[]):
                        if box.get("file")!=asset["file"] or box.get("step")!=panel["step"] or box.get("status")!="attached":continue
                        if box.get("panel_id","")!=panel.get("panel_id",""):continue
                        if box.get("box_number") is None:continue
                        boxes[box["box_number"]]={k:box[k] for k in ("box_number","id","bbox_xyxy","annotated_bbox_xyxy") if k in box}
            frames.append({"step":panel["step"],"panel_id":panel.get("panel_id",""),
                           "boxes":[boxes[i] for i in sorted(boxes)[:5]]})
        out["frames"]=frames;assets.append(out)
    # wire_payload uses panel identifiers for attachment labels; retain only those identifiers and steps.
    for a in assets:
        if a["layout"]=="temporal_contact_sheet":a["panels"]=[{k:v for k,v in x.items() if k in ("step","panel_id")} for x in a["frames"]]
    feedback={"scope":"eight public practice starts only","task":f["task"],"parent_sha256":f["parent_sha256"],"probes":probes,
              "cases":cases,"attachments":assets,"previous_public_proposals":history[-3:],
              "measurement_convention":"Only measured calls and kinematic/visual observations are facts. Progress is per target in S1..S5 order. S1/S2 never count as physical subgoals. A missing check means unknown. Raw RGB views and numbered panels refer only to their own step."}
    descriptions=("Visible candidate records with id, score, camera, step, bbox, center_xyz_m, text. Identity remains to be confirmed.",
                  "Read ranked checked poses for the ID, empty if none. Zero actions.",
                  "Read operation, reason, step range, macro cost, last motion and residual. Check membership before indexing.",
                  "Read fixed camera. Returns a grounded ID or None. between takes two reference IDs. exclude takes IDs.",
                  "Empty hand. Move wrist to read printed package text. side auto/left/right. Returns confirmed ID or None.",
                  "True only for a confirmed grip. False includes an uncertain hand.",
                  "rim for bowl, can for packages. Returns true after measured lift; rank 0/1/2 addresses checked poses. A failed call may leave an uncertain grip.",
                  "Checked carry and release. avoid is a sequence of IDs. reserve_slot keeps space for a second object; requires measured usable floor. Failure before release may leave object held.",
                  "Zero actions. Checks the exact previously released object against the registered container.",
                  "Approach and grip middle handle, test-pull, extend, release, withdraw and verify. travel_m is total extension from initial reference; pull_steps 3..6.")
    contract=dict(body["contract"])
    contract.pop("optional_diagnosis",None);contract.pop("skill_methods",None)
    header={"rules":PATCH_RULES,"skills":dict(dict(zip(API,descriptions)),**NEW_API),"limits":BUDGET,"stage_definition":STAGES,
            "policy_contract":contract,"feedback":feedback,
            "reply":{"task":f["task"],"parent_sha256":f["parent_sha256"],"expected_stage":"S1..S5","hypothesis":"chosen prediction",
                     "edits":[{"old":"unique parent span","new":"replacement"}],"reflection":{"alternative":"other plausible cause","falsifier":"measurable observation"}},
            "helper_options":{"current_sha256":sha(helper),"replace_using":HELPER_FORMAT,"adopt_using":{"use_sha256":"one offered exact digest"},
                              "available_verified":list(offered)}}
    # Preserve the eight-row roster, useful branch receipts and checked image identities on very long packets.
    def chars():return len(canonical(header))
    if chars()>20000:
        for row in probes:
            c=row["last_call"]
            if c:row["last_call"]={k:c[k] for k in ("operation","status","reason","macros_used","macros_remaining") if k in c}
    if chars()>20000:
        for case in cases:case["measurements"]=case["measurements"][-2:]
        for asset in assets:
            for panel in asset["frames"]:panel["boxes"]=panel["boxes"][:2]
    if chars()>19500:
        for case in cases:
            case["stages"]=case["stages"].get("prefix_by_target",{})
            for call in case["measured_calls"]:
                checks=call.get("last_checks",[])
                call["last_checks"]=[{k:v for k,v in c.items() if k in ("kind","phase","reason","status","exclusions")} for c in checks[-1:]]
                call["last_motion"]={k:v for k,v in call.get("last_motion",{}).items() if k in ("phase","reason","residual_m","path_clear")}
    if chars()>19500:
        for case in cases:
            for call in case["measured_calls"]:
                for c in call.get("last_checks",[]):c.pop("exclusions",None)
            case["measured_calls"]=case["measured_calls"][-3:]
    if chars()>20000:raise ValueError("Compact factual feedback exceeds 20,000 characters; review exporter")
    header["parent_source"]=parent
    header["bound_helper_source"]=helper
    header["offered_sources"]=offered
    header["character_counts"]={"non_source":len(canonical({k:v for k,v in header.items() if k not in ("parent_source","bound_helper_source","offered_sources")})),
                                "policy_sources":len(parent)+len(helper)+sum(map(len,offered.values()))}
    return header,images,parent


def wire(body,images,max_tokens):
    # Reuse the provider's original model, reasoning settings and multimodal serialization.
    _,payload=wire_payload(body,images,max_tokens)
    txt=canonical(body)
    payload["messages"][-1]["content"][0]["text"]=txt
    return txt,payload
