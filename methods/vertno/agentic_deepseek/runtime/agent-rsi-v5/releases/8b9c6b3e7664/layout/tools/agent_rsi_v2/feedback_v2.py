"""Export anonymous development probes, with verified upright RGB and public measurements."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from evidence_v2 import FailureTimeline, failed_inspection, moment_tag, pending_measurement
from policy_review_v2 import public_contract
from process_eval import ProcessObserver, TARGETS, numeric, vector


DIFF_LIMIT = 2400
HISTORY_LIMIT = 10
CAMERAS = ("agentview", "wrist")
ORIENTATION = "upright_horizontal_flip_of_public"
SCOPE = "development_probes_only"
ROLE = "development_probe"
STATES = ("PASS", "FAIL", "UNKNOWN")
DIAGNOSTIC_KINDS = {"inspection_view", "inspection_reading", "inspection_hint", "preclose_observation", "grip_observation",
                    "grip_recovery", "wrist_geometry", "changed_rim_approach","motion_check","grasp_plan",
                    "inspection_outcome","drawer_observation","skill_receipt","inspection_pose_hint","wrist_background"}
EVENT_KINDS = DIAGNOSTIC_KINDS | {"identity", "contact", "lift", "delivery", "release", "settled",
                                 "drawer_motion", "drawer_settled", "observation_gap", "provider_error","camera_candidates"}
CAMERA_CONTRACT = {
    "orientation": ORIENTATION, "units": "pixels", "origin": "top-left",
    "source_grid": "mirrored_public_rgb", "sent_grid": "upright_rgb",
    "pixel_center": "For sensor width W and row offset Y, sent_x = W - 1 - source_x and sent_y = Y + source_y. An individual PNG has Y=0.",
    "xyxy_half_open": "Source [x0,y0,x1,y1] becomes [W-x1,Y+y0,W-x0,Y+y1] in the left clean panel; the right copy adds W to each x.",
    "box_matching": "Only an attached image_box has a verified camera, capture step, file and sent-grid bbox_xyxy.",
    "world_measurements": "Camera image mirroring does not transform world XYZ (metres), axis directions, or quaternions.",
    "numbered_boxes": "A row preserves the upright image at left; matched boxes appear on a copy at right. In temporal sheets, "
                      "A and B mark different real captures by the same camera. Box A1 belongs to row A. "
                      "bbox_xyxy and annotated_bbox_xyxy include the row's y_offset. Source boxes use the original sensor grid.",
}


def digest(raw):
    return sha256(raw).hexdigest()


def known_flag(value):
    return value if type(value) is bool else None


def fields(data, keys):
    def public_value(value):
        if isinstance(value, list):
            return all(public_value(x) for x in value)
        return value is None or type(value) in (str, bool, int, float)
    return {key: data[key] for key in keys if key in data and public_value(data[key])}


def probe_rows(rows, task):
    rows = list(rows)
    if task not in TARGETS or len(rows) > 8:
        raise ValueError("Feedback accepts up to eight selected-task development probes")
    for row in rows:
        phase, role = row.get("phase"), row.get("source_role")
        if row.get("task") != task or role not in (None, ROLE):
            raise ValueError("Unexpected task or role in the development probes")
        if phase == "baseline" and role == ROLE:
            continue  # Caller checked membership in the preregistered probe set.
        if isinstance(phase, str) and re.fullmatch(r"r\d{2}p", phase):
            continue
        if phase is None and "eid" not in row:  # In-memory synthetic checks without a ledger.
            continue
        raise ValueError("Only selected baseline probes and development probe phases may enter feedback")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("A development probe was supplied more than once")
    return rows


def trial_folder(study, row):
    if not re.fullmatch(r"[0-9]+", str(row["id"])):
        raise ValueError("Invalid trial record identifier")
    folder = study / "trials" / str(row["id"])
    if folder.resolve() != folder:
        raise ValueError("Development evidence must reside in its own trial directory")
    return folder


def local_file(folder, name):
    path = folder / name
    if path.resolve() != path:
        raise ValueError("Development evidence cannot point into a different trial")
    return path


def public_failure(issue):
    if not isinstance(issue, dict):
        return None
    return fields(issue, ("kind", "query", "stage", "state", "step", "reason", "expected_stage", "dependency"))


def diagnosis(task, process, events, success):
    """Reconcile the historical first observation with later positive, same-target evidence."""
    scored_first = process.get("first_failure")
    history = process.get("failure_history") or []
    first = history[0] if history else scored_first
    disposition = "no_recorded_incident"
    blocker = None
    focus_index = None
    trace_status = "no_public_event_trace"
    if events:
        observer, timeline = ProcessObserver(task), FailureTimeline()
        for index, event in enumerate(events):
            observer(event)
            timeline.update(observer, event, index)
        replay = observer.result(end_step=process.get("public_end_step"))
        trace_status = "matched_public_replay" if all(
            key in process and process[key] == replay[key]
            for key in ("progress_units", "prefix_by_target", "first_failure")
        ) else "public_trace_does_not_match_scored_summary"
        if trace_status == "matched_public_replay":
            incident = timeline.incidents[0] if timeline.incidents else None
            first = incident or first
            if incident:
                disposition = incident.get("resolved_by", "still_unresolved")
            elif first:
                disposition = "no_measurement_recorded"
            active = timeline.focus(observer)
            if active:
                blocker, focus_index = active, active["event_index"]
    if trace_status != "matched_public_replay" and first:
        frontier = process.get("first_unresolved_by_target", {}).get(first.get("query"), {})
        if first.get("kind") == "missing_measurement":
            disposition = "no_measurement_recorded"
        elif not first.get("dependency") and frontier.get("stage") == first.get("stage"):
            blocker = first
            disposition = "at_reported_frontier_recovery_unverified"
        else:
            disposition = "recovery_unverified"
        if isinstance(scored_first, dict) and scored_first.get("kind") != "missing_measurement":
            reached = process.get("first_unresolved_by_target", {}).get(scored_first.get("query"), {})
            if reached.get("stage") == scored_first.get("stage"):
                blocker = scored_first
    if success is True:
        blocker, focus_index = None, None
        if disposition in ("still_unresolved", "at_reported_frontier_recovery_unverified"):
            disposition = "official_goal_reached_without_stage_confirmation"
    elif blocker is None:
        blocker = pending_measurement(task, process)
        if blocker is None and success is False:
            blocker = {"kind": "official_goal_unmet_after_public_stages", "state": "UNKNOWN", "step": None}
    return {
        "first_failure": public_failure(scored_first), "chronological_first_failure": public_failure(first),
        "first_failure_disposition": disposition,
        "blocking_failure": public_failure(blocker), "trace_status": trace_status,
    }, focus_index


def inspect_probe(study, task, row, index):
    scored = row.get("status") == "scored"
    result = (row.get("result") or {}) if scored else {}
    official, process = result.get("official", {}), result.get("process", {})
    success = known_flag(official.get("success_1_0x"))
    folder = trial_folder(study, row)
    trace = local_file(folder, "measurements.jsonl")
    events = []
    if scored and trace.is_file():
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
    archived_file=local_file(folder,"camera-candidates.jsonl")
    archived_views=[]
    if scored and archived_file.is_file():
        archived_views=[json.loads(line) for line in archived_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary, focus = diagnosis(task, process, events, success)
    inspection=failed_inspection(events,summary["blocking_failure"]) if success is False else None
    summary.update(slot=f"P{index + 1:02d}", source_role=ROLE, success=success,
                   progress=process.get("progress_units"), macro=official.get("macro_turns"))
    return {"summary": summary, "events": events, "archived_views":archived_views, "focus": focus, "result": result, "folder": folder,
            "inspection":inspection,
            "scored": scored, "source_id": row["id"]}


def reason_key(issue):
    if not issue:
        return ("no_recorded_failure", None, None, None, None)
    return tuple(issue.get(k) for k in ("kind", "query", "stage", "state", "reason"))


def histogram(rows, key):
    groups = Counter(reason_key(r["summary"][key]) if r["scored"]
                     else ("probe_not_scored", None, None, "UNKNOWN", None) for r in rows)
    return [dict(zip(("kind", "query", "stage", "state", "reason"), reason), count=count)
            for reason, count in groups.most_common()]


def examples(rows):
    # Represent the commonest unresolved reasons across all probes. Pick the median by
    # progress/turns in each stratum. A success can serve as a contrast when only one
    # distinct failure reason was observed.
    groups = defaultdict(list)
    for row in rows:
        obs = row["summary"]
        if row["scored"]:
            inspection=row.get("inspection")
            clue=(any("strongest_partial_text" in m["roles"] for m in inspection["moments"]) if inspection else None)
            groups[(obs["success"], reason_key(obs["blocking_failure"]),clue)].append(row)
    ordered = sorted(groups, key=lambda key: ({False: 0, True: 1, None: 2}[key[0]], -len(groups[key])))
    chosen = []
    for key in ordered[:2]:
        group = sorted(groups[key], key=lambda row: (row["summary"]["progress"] or 0, row["summary"]["macro"] or 0))
        chosen.append(group[(len(group) - 1) // 2])
    return chosen


def export_frames(study, out, probe, number):
    attachments = []
    frames = probe["result"].get("frames", {})
    inspection=probe.get("inspection")
    moments={moment_tag(m):m for m in inspection["moments"]} if inspection else {}
    for moment in (moments or ("before","after")):
        stored=moment
        if moment in moments:
            stored=next((k for k in ("before","after","prior_clue","reading","last_reading") if k in frames and
                         frames[k].get("step")==moments[moment]["step"]),None)
        if stored not in frames:
            continue
        data = frames[stored]
        if type(data.get("step")) is not int or data["step"] < 0:
            raise ValueError("Invalid observed frame step")
        for cam in CAMERAS:
            rel = data.get("views", {}).get(cam)
            if rel is None:
                continue
            path = local_file(probe["folder"], f"{stored}/{cam}.png")
            if not isinstance(rel, str) or (study / rel).absolute() != path or Path(rel).is_absolute():
                raise ValueError("Camera image does not belong to this development probe and moment")
            if not path.is_file():
                raise ValueError("Missing recorded camera image")
            raw = path.read_bytes()
            original = digest(raw)
            if original != data.get("artifact_sha256", {}).get(path.name):
                raise ValueError("Image differs from its trial-time SHA-256")
            name = f"case{number}-{moment}-{cam}.png"
            with Image.open(BytesIO(raw)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError("Expected a recorded RGB PNG")
                width, height = image.size
                upright=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                upright.save(out / name, format="PNG")
                clean_sha=digest(upright.tobytes()); source_rgb_sha=digest(image.tobytes())
            attachments.append({
                "file": name, "sha256": digest((out / name).read_bytes()), "source_sha256": original,
                "camera": cam, "when": moment, "step": data["step"], "width": width,
                "height": height, "sensor_width": width,"layout":"single_clean","orientation": ORIENTATION,
                "clean_rgb_sha256":clean_sha,"source_rgb_sha256":source_rgb_sha,
            })
            if moment in moments:
                attachments[-1]["roles"]=moments[moment]["roles"]
    return attachments


def image_box(raw, assets, *, camera=None, step=None, ident=None):
    source = vector(raw.get("bbox"), 4)
    if source is None:
        return None
    camera, step = raw.get("source_camera", camera), raw.get("source_step", step)
    item = {"source_bbox_xyxy": source, "source_grid": "mirrored_public_rgb",
            "camera": camera if camera in CAMERAS else None, "step": step if type(step) is int else None}
    if isinstance(raw.get("id", ident), str):
        item["id"] = raw.get("id", ident)
    if isinstance(raw.get("label"),str):
        item["label"]=raw["label"]
    if numeric(raw.get("score")):
        item["score"] = raw["score"]
    if camera not in CAMERAS or type(step) is not int:
        return dict(item, status="unverified_source")
    asset = next((a for a in assets if (a["camera"], a["step"]) == (camera, step)), None)
    if asset is None:
        return dict(item, status="no_matching_attachment")
    x0, y0, x1, y1 = source
    width, height = asset.get("sensor_width",asset["width"]), asset["height"]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return dict(item, status="unverified_source", status_reason="bbox_outside_source_grid")
    return dict(item, status="attached", file=asset["file"], bbox_xyxy=[width - x1, y0, width - x0, y1])


# Each key comes from the frozen sensor/skill implementation. In particular, the whole
# provider result, policy exception, harness telemetry and episode metadata are never sent.
MEASUREMENTS = """
kind step query track_id method candidate_ids center_xyz goal_xyz eef_xyz goal_quat_xyzw
eef_quat_xyzw path_clear ik_checked wrist_between object_before_xyz object_after_xyz
eef_before_xyz eef_after_xyz bottom_gap_interval_m target_residual_m gripper_opening_m
same_id relative_xyz reason container_id container_hull_xy object_xy object_xyz
object_bottom_interval_z container_z_range object_bottom_z container_support_z
container_rim_z retreat_eef_xyz released cabinet_id handle_id steps outward_unit
eef_positions safe_to_open jaws_opened expected_stage object_radius_m container_margin_m
object_boundary_margin_q03_m source expected_width_m pre_wrist closed_wrist opening_m
contact eye_xyz optical_axis_world fixed_target_xyz fixed_center table_z_m grasp_confirmed
opening_path_clear opening_before_m opening_after_m visible_settled local_support_visible
release_eef_xyz release_object_xyz release_step anchor_ids anchors_xyz handle_xyz front_plane_points
jaw_openings post_release_index wrist_before_open contact_verified below_interval_m source_bottom_z
partial_word preferred_azimuth_delta_deg source_step
verified operation original_cabinet_id observed_cabinet_id middle_depth_search top_reference_points
lower_reference_and_observed_depth_m lower_valid_pixels middle_profile_sigma_m middle_template_coverage
middle_translation_m middle_visible_pixels nearer_fraction static_front_sample_xyz front_height_m front_width_m
witness_step observed_gap_pixels observed_pad_neighbourhood_pixels unexplained_pad_pixels
wrist_handle_between rival_at_fingers moved_views matched_views requested_side wrist_id basket_id
""".split()
EVIDENCE_FIELDS = """
reason category score anchors anchor_queries anchor_centers other_handle_ids outward_unit
front_plane_point cabinet_id observed_points geometry_candidates generated generated_after_shape_filter
width_rejections object_collisions pre_ik pre_collisions goal_ik goal_collisions wrist_between
opening_m expected_width_m wrist_closed wrist_lifted support_z_m radius_m handles cabinets
front_fits fixed_id wrist_id eye_xyz optical_axis_world candidate_ids plates ramekins z_and_id
wrist_source_camera wrist_source_step observed_while_querying revalidated_step
fixed_center unique_fixed_and_wrist continuous finger_pixels finger_agreement_pixels in_gap_pixels
same_surface_candidates fixed_candidates prior_center
observed_wrist_rays basket_depth_matches fraction
""".split()


def tracked_map(mapping):
    if not isinstance(mapping, dict):
        return {}
    return {k: v for k, v in mapping.items() if isinstance(k, str) and re.fullmatch(r"[aw][1-9][0-9]*", k)}


def public_evidence(raw):
    if not isinstance(raw, dict):
        return {}
    result = fields(raw, EVIDENCE_FIELDS)
    if "wrist_candidates" in raw:
        result["wrist_candidates"] = {k:n for k,n in tracked_map(raw["wrist_candidates"]).items()
                                      if type(n) is int and n>=0}
    if isinstance(raw.get("behind_front_fragments"),dict):
        result["overlapping_fragments_behind_cabinet"] = sorted(tracked_map(raw["behind_front_fragments"]))
    if "candidate_centers" in raw:
        result["candidate_centers"] = {k: v for k, v in tracked_map(raw["candidate_centers"]).items() if vector(v, 3)}
    if "readings" in raw:
        readings = {}
        for tid, value in tracked_map(raw["readings"]).items():
            if not isinstance(value, dict):
                continue
            reading = fields(value, ("product", "reason", "visible_words", "graphic", "model_category", "observed_step", "observed_view",
                                     "crop_gravity_ccw_deg","adjacent_packages_masked"))
            reading["ocr"] = [fields(line, ("text", "score")) for line in value.get("ocr", []) if isinstance(line, dict)]
            readings[tid] = reading
        result["readings"] = readings
    if isinstance(raw.get("wrist_evidence"), dict):
        result["wrist_evidence"] = public_evidence(raw["wrist_evidence"])
    if isinstance(raw.get("assembled_words"),dict) and isinstance(raw.get("views"),list):
        result["assembled_words"]=fields(raw["assembled_words"],("product","prefix","suffix","overlap","prefix_step",
                                                                 "suffix_step","view_separation_deg"))
        result["views"]=[public_evidence(v) for v in raw["views"][:2] if isinstance(v,dict)]
    return result


def public_event(event, assets):
    result = fields(event, MEASUREMENTS)
    if event.get("kind")=="camera_candidates":
        result.update(fields(event,("source_camera","source_step","origin","source_record_sha256")))
    if event.get("kind")=="drawer_observation" and isinstance(event.get("top_match_by_id"),dict):
        result["top_match_by_id"]={k:v for k,v in tracked_map(event["top_match_by_id"]).items() if numeric(v)}
    if event.get("kind") in ("motion_check","grasp_plan","inspection_outcome","drawer_observation"):
        result.update(fields(event,("status","reason","phase","residual_m","angle_rad","ik_checked","path_clear","attempt",
                                    "goal_xyz","eef_xyz","start_step","macro_before","macro_after","rank","selected_rank","requested_rank","grasp_rank",
                                    "previous_residual_m","remaining_macro","waypoints_xyz","routes_checked","cache_hit",
                                    "approach_m","generated","width_rejections","pre_ik","goal_ik","pre_collisions","goal_collisions")))
        option_fields=("rank","source","width_m","pre_xyz","contact_xyz","pre_quat_xyzw","contact_quat_xyzw",
                       "ik_checked","path_clear","pre_ik","pre_clear","contact_ik","contact_clear","status","reason")
        for name in ("candidates","options","ranked","grasp_options"):
            if isinstance(event.get(name),list):
                result[name]=[fields(v,option_fields) for v in event[name] if isinstance(v,dict)]
        if isinstance(event.get("chosen"),dict):
            result["chosen"]=fields(event["chosen"],option_fields)
        for name in ("counts","rejections","rejection_counts","diagnostics","stats","exclusions"):
            if isinstance(event.get(name),dict):
                result[name]=fields(event[name],EVIDENCE_FIELDS+["survivors","feasible","ranked","total","unreachable"])
                if isinstance(event[name].get("rejection_examples"),list):
                    result[name]["rejection_examples"]=[fields(v,option_fields) for v in event[name]["rejection_examples"] if isinstance(v,dict)]
    if event.get("kind")=="skill_receipt":
        result.update(operation_receipt(event))
    evidence = event.get("evidence") or {}
    if evidence:
        result["evidence"] = public_evidence(evidence)
    if "wrist_ids" in event:
        result["wrist_ids"] = {k: known_flag(v) for k, v in tracked_map(event["wrist_ids"]).items()}
    if "prior_support_sample" in event:
        sample = event["prior_support_sample"]
        result["prior_support_sample"] = (fields(sample, ("step", "xyz", "bottom_interval", "support_z", "margin", "boundary", "local_floor"))
                                          if isinstance(sample, dict) else None)
    boxes = [image_box(raw, assets) for raw in event.get("boxes", []) if isinstance(raw, dict)]
    if "bbox" in event:
        boxes.append(image_box(event, assets, ident=event.get("track_id")))
    if isinstance(evidence, dict):
        if "bbox" in evidence and "bbox" not in event:
            boxes.append(image_box(evidence, assets, camera=event.get("source_camera"),
                                   step=event.get("source_step"), ident=event.get("track_id")))
        if "wrist_bbox" in evidence:
            boxes.append(image_box({"bbox": evidence["wrist_bbox"]}, assets, camera=evidence.get("wrist_source_camera"),
                                   step=evidence.get("wrist_source_step"), ident=evidence.get("wrist_id")))
        for view in evidence.get("views",[]):
            if isinstance(view,dict) and "wrist_bbox" in view:
                boxes.append(image_box({"bbox":view["wrist_bbox"]},assets,camera=view.get("wrist_source_camera"),
                                       step=view.get("wrist_source_step"),ident=view.get("wrist_id")))
    if any(boxes):
        result["image_boxes"] = [box for box in boxes if box]
    return result


def operation_receipt(event):
    result=fields(event,("operation","status","reason","query","track_id","start_step","end_step",
                         "macro_before","macro_after","macros_used","macros_remaining"))
    for key,names in (("arguments",("query","track_id","kind","container_id","between","exclude","avoid","side","reserve_slot",
                      "approach_m","lift_m","grasp_rank","clearance_m","drop_gap_m","trial_m","travel_m","pull_steps")),
                      ("before",("step","eef_xyz","eef_quat_xyzw","gripper_opening_m")),
                      ("after",("step","eef_xyz","eef_quat_xyzw","gripper_opening_m")),
                      ("last_motion",("status","reason","phase","step","residual_m","angle_rad","ik_checked","path_clear",
                                      "attempt","goal_xyz","eef_xyz","macro_before","macro_after"))):
        result[key]=fields(event[key],names) if isinstance(event.get(key),dict) else None
    if event.get("placement_trace"):
        result["placement_trace"] = [fields(row,("phase","reason","reached","unread","step","radius_m","counts",
                       "tried_routes","floor_points","floor_height_m","side","accepted_views","source_camera"))
                       for row in event["placement_trace"][-4:] if isinstance(row,dict)]
    returned=event.get("result")
    if isinstance(returned,dict):
        result["result"]=fields(returned,("count",))
    elif returned is None or type(returned) in (str,bool):
        result["result"]=returned
    return result


def operation_trace(events):
    calls=[];pending=[]
    details={"motion_check","grasp_plan","inspection_outcome","inspection_pose_hint","wrist_background","drawer_observation"}
    for event in events:
        if event.get("kind") in details:
            pending.append(event)
        elif event.get("kind")=="skill_receipt":
            row=operation_receipt(event);start=row.get("start_step");end=row.get("end_step")
            row["checks"]=[]
            for check in pending:
                if type(start) is int and type(end) is int and type(check.get("step")) is int and start<=check["step"]<=end:
                    detail=public_event(check,[])
                    detail.pop("image_boxes",None)
                    row["checks"].append(detail)
            calls.append(row)
            pending=[]
    return {"status":"recorded" if calls else "not_recorded","calls":calls}


def number_boxes(folder, assets, measurements):
    """Keep the complete clean RGB panel. Deduplicate only identical per-file track+geometry."""
    for asset in assets:
        boxes=[b for event in measurements for b in event.get("image_boxes",[])
               if b.get("status")=="attached" and b["file"]==asset["file"]]
        if not boxes:
            continue
        file=folder/asset["file"]
        with Image.open(file) as image:
            clean=image.convert("RGB")
        w,h=clean.size
        marked=clean.copy()
        draw=ImageDraw.Draw(marked);font=ImageFont.load_default()
        numbers={}
        for box in boxes:
            key=(box.get("id"),tuple(box["bbox_xyxy"]))
            x0,y0,x1,y1=box["bbox_xyxy"]
            number=numbers.setdefault(key,len(numbers)+1)
            box.update(box_number=number,annotated_bbox_xyxy=[w+x0,y0,w+x1,y1])
        occupied=[]
        colors=((255,216,0),(0,241,255),(255,129,251),(119,255,120),(255,153,65))
        for (_,coords),number in numbers.items():
            x0,y0,x1,y1=coords
            lo=int(x0);hi=max(int(x0),math.ceil(x1)-1)
            top=int(y0);bottom=max(top,math.ceil(y1)-1)
            color=colors[(number-1)%len(colors)]
            draw.rectangle((lo,top,hi,bottom),outline=color,width=1)
            label=asset.get("panel_id","")+str(number)
            tw=min(w,math.ceil(draw.textlength(label,font=font))+4);th=min(h,13)
            options=[(lo,top),(hi+1-tw,top),(lo,bottom+1-th),(hi+1-tw,bottom+1-th),
                     (lo,top-th),(hi+1,top)]
            candidates=[(max(0,min(x,w-tw)),max(0,min(y,h-th))) for x,y in options]
            def overlap(p):
                x,y=p
                return sum(max(0,min(x+tw,r)-max(x,l))*max(0,min(y+th,b)-max(y,t)) for l,t,r,b in occupied)
            tx,ty=min(candidates,key=overlap)
            occupied.append((tx,ty,tx+tw,ty+th))
            draw.rectangle((tx,ty,tx+tw-1,ty+th-1),fill=(12,12,12))
            draw.text((tx+1,ty),label,font=font,fill=color)
        board=Image.new("RGB",(2*w,h));board.paste(clean,(0,0));board.paste(marked,(w,0))
        board.save(file,format="PNG")
        asset.update(width=2*w,layout="clean_left_annotated_right",sha256=digest(file.read_bytes()),
                     annotated_rgb_sha256=digest(marked.tobytes()),
                     boxed_objects=len(numbers))


def mark_temporal_panels(assets):
    """Each same-camera pair shares one attachment when more than four captures would be sent."""
    if len(assets)<=4:return
    for camera in CAMERAS:
        seq=sorted((a for a in assets if a["camera"]==camera),key=lambda a:a["step"])
        for i in range(0,len(seq),2):
            if len(seq[i:i+2])==2:
                seq[i]["panel_id"],seq[i+1]["panel_id"]="A","B"


def pack_temporal_panels(folder, number, assets, measurements):
    if not any("panel_id" in a for a in assets):
        return assets
    packed=[]
    for camera in CAMERAS:
        seq=sorted((a for a in assets if a["camera"]==camera),key=lambda a:a["step"])
        for i in range(0,len(seq),2):
            group=seq[i:i+2]
            if len(group)==1:
                packed.extend(group);continue
            name=f"case{number}-{camera}-{group[0]['step']}-{group[1]['step']}.png"
            head=20
            board=Image.new("RGB",(max(a["width"] for a in group),sum(a["height"]+head for a in group)),(25,29,33))
            draw=ImageDraw.Draw(board)
            panels=[];y=0
            for asset in group:
                ident=asset["panel_id"]
                title=f"{ident}   {camera}   step {asset['step']}   "+", ".join(asset.get("roles",[]))
                draw.text((3,y+2),title,fill="white",font=ImageFont.load_default())
                y+=head
                path=folder/asset["file"]
                with Image.open(path) as view:
                    board.paste(view,(0,y))
                panels.append({**{k:v for k,v in asset.items() if k not in ("file","sha256")},"x_offset":0,"y_offset":y})
                for event in measurements:
                    for box in event.get("image_boxes",[]):
                        if box.get("file")!=asset["file"]:continue
                        for key in ("bbox_xyxy","annotated_bbox_xyxy"):
                            if key in box:
                                x0,y0,x1,y1=box[key];box[key]=[x0,y0+y,x1,y1+y]
                        box.update(file=name,panel_id=ident,box_label=ident+str(box["box_number"]))
                path.unlink()  # Only this export's staged, derived intermediate.
                y+=asset["height"]
            board.save(folder/name,format="PNG")
            packed.append({"file":name,"camera":camera,"layout":"temporal_contact_sheet","orientation":ORIENTATION,
                           "width":board.width,"height":board.height,"panels":panels,"sha256":digest((folder/name).read_bytes())})
    return packed


def nearby_measurements(probe, assets):
    events = probe["events"]
    if not events and not probe.get("archived_views"):
        return []
    summary = probe["summary"]
    blocker = summary["blocking_failure"] or {}
    index = probe["focus"]
    if index is None:
        index = next((i for i,e in enumerate(events) if blocker.get("step") is not None and
                      all(e.get(k) == blocker.get(k) for k in ("step", "kind", "query"))), len(events) - 1)
    useful = [i for i, e in enumerate(events) if e.get("kind") in EVENT_KINDS and e["kind"]!="camera_candidates"]
    near = sorted(useful, key=lambda i: (abs(i-index), i))[:5]
    inspection=probe.get("inspection")
    if inspection:
        moments={m["step"]:m for m in inspection["moments"]}
        for i in useful:
            event=events[i];moment=moments.get(event.get("step"))
            if (event["kind"]=="inspection_pose_hint" and event.get("query")==inspection["target"]
                    and event.get("source_step") in moments
                    and "prior_same_track_text_hint" in moments[event["source_step"]]["roles"]):
                near.append(i)
            if not moment:continue
            if (event["kind"]=="inspection_reading" and event.get("track_id")==moment.get("track_id")
                    or event["kind"]=="inspection_pose_hint" and event.get("query")==inspection["target"]
                    or event["kind"] in ("observation_gap","inspection_view","inspection_outcome","skill_receipt")
                    and event.get("query")==inspection["target"]):
                near.append(i)
    for kind in DIAGNOSTIC_KINDS:
        match = [i for i in useful if events[i]["kind"] == kind and (
            not blocker.get("query") or events[i].get("query") == blocker["query"])]
        if match:
            near.append(min(match, key=lambda i: abs(i-index)))
    output=[public_event(events[i], assets) for i in sorted(set(near))]
    pictured={(a["camera"],a["step"]) for a in assets}
    for event in [*events,*probe.get("archived_views",[])]:
        if (event.get("kind")=="camera_candidates" and
                (event.get("source_camera"),event.get("source_step")) in pictured):
            output.append(public_event(event,assets))
    return output


def commands(probe):
    path = local_file(probe["folder"], "commands.json")
    if not path.is_file():
        return {"status": "not_recorded", "commands": []}
    log = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(log, list):
        raise ValueError("Expected the recorder's public macro list")
    rows, unrecognized = [], 0
    for i, item in enumerate(log):
        values = item.get("command") if isinstance(item, dict) else None
        if not (vector(values, 4) or vector(values, 7)):
            unrecognized += 1
            continue
        rows.append({"turn": i + 1, "step": item.get("step"), "eef_before_xyz_m": vector(item.get("eef"), 3),
                     "end_step":item.get("end_step"),"before":fields(item.get("before") or {},("step","eef_xyz","gripper_opening_m")),
                     "after":fields(item.get("after") or {},("step","eef_xyz","gripper_opening_m")),
                     "target_xyz_m": values[:3], "target_axis_angle_rad": values[3:6] if len(values) == 7 else None,
                     "gripper_command": values[-1]})
    return {"status": "recorded", "control_mode": "macro_target_eef", "recorded_count": len(log),
            "unrecognized_format_count": unrecognized, "commands": rows}


def official_summary(probes, task):
    result = {"source_role": ROLE, "task": task, "slots": len(probes), "scored": sum(p["scored"] for p in probes)}
    for key in ("success_1_0x", "success_1_5x"):
        flags = [known_flag(p["result"].get("official", {}).get(key)) for p in probes]
        result[key] = {"successes": flags.count(True), "denominator": len(flags) - flags.count(None),
                       "unobserved": flags.count(None)}
    return result


def stage_details(task, process):
    detail = {"prefix_by_target": {}, "best_observed_by_target": {}, "stages": {},
              "first_unresolved_by_target": {}}
    detail.update(fields(process, ("public_end_step", "last_measurement_step", "terminal_observation_unscored")))
    for target in TARGETS[task]:
        for name in ("prefix_by_target", "best_observed_by_target"):
            value = process.get(name, {}).get(target)
            if type(value) is int and 0 <= value <= 5:
                detail[name][target] = value
        detail["stages"][target] = {stage: state for stage, state in process.get("stages", {}).get(target, {}).items()
                                    if stage in ("S1", "S2", "S3", "S4", "S5") and state in STATES}
        frontier = process.get("first_unresolved_by_target", {}).get(target)
        if isinstance(frontier, dict):
            detail["first_unresolved_by_target"][target] = fields(frontier, ("stage", "state"))
    detail["issues"] = [fields(v, ("query", "kind", "step")) for v in process.get("issues", []) if isinstance(v, dict)]
    return detail


def public_history(history, task):
    result = []
    for entry in history[-HISTORY_LIMIT:]:
        if entry.get("task", task) != task:
            raise ValueError("Patch history must concern the selected task")
        if entry.get("kind") == "invalid_model_output":
            if (entry.get("resets") != 0 or (entry.get("decision") or {}).get("rejected_generation") is not True
                    or any(key in entry for key in ("change_diff", "diff", "observed_probe"))):
                raise ValueError("An invalid generation cannot claim a policy edit or trials")
            reason = entry.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("The frozen model-output rejection needs its validation reason")
            result.append({"kind": "invalid_model_output", "round": entry["round"], "task": task,
                           "resets": 0, "decision": {"rejected_generation": True}, "reason": reason[:400],
                           "reason_truncated": len(reason) > 400, "diff_status": "not_applicable"})
            continue
        row = fields(entry, ("round", "task", "parent_sha256", "child_sha256", "parent_bundle",
                             "bundle", "patch_sha256", "expected_stage"))
        for key in ("hypothesis", "diagnosis"):
            if isinstance(entry.get(key), str):
                value = entry[key]
                row[key] = value[:600]
                if len(value) > 600:
                    row[key + "_truncated"] = True
        decision = entry.get("decision") or {}
        row["decision"] = {key: known_flag((decision.get(arm) or {}).get(key))
                           for arm, key in (("official", "promoted"), ("exploration", "retained"))}
        diff = entry.get("change_diff", entry.get("diff"))
        if isinstance(diff, str):
            actual = digest(diff.encode("utf-8"))
            if entry.get("diff_sha256") is not None and entry["diff_sha256"] != actual:
                raise ValueError("Frozen history diff differs from its receipt")
            omitted = max(0, len(diff) - DIFF_LIMIT)
            half = DIFF_LIMIT // 2
            row.update(change_diff=diff if not omitted else diff[:half] + f"\n[... {omitted} characters omitted ...]\n" + diff[-half:],
                       diff_sha256=actual, diff_original_chars=len(diff), diff_omitted_chars=omitted,
                       diff_truncated=bool(omitted), diff_status="available")
        else:
            row["diff_status"] = "unavailable"
        if entry.get("observed_probe"):
            observed = entry["observed_probe"]
            if len(observed) > 8:
                raise ValueError("Unexpected observed probe count in patch history")
            row["observed_probe"] = []
            for i, item in enumerate(observed):
                phase = item.get("phase")
                if ((phase is not None and not re.fullmatch(r"r\d{2}p", str(phase)))
                        or (item.get("source_role") != ROLE and phase is None)
                        or item.get("source_role") not in (None, ROLE)):
                    raise ValueError("Patch history can only contain explicitly selected development probes")
                proc = item.get("process") or {}
                row["observed_probe"].append({"slot": f"P{i+1:02d}", "source_role": ROLE,
                    "success": known_flag(item.get("standard_success")), "progress": proc.get("progress_units"),
                    "first_failure": public_failure(proc.get("first_failure"))})
        result.append(row)
    return result


def export_feedback(study, out, *, task, parent, parent_sha, source, rows, baseline=False, history=(),contrast=False):
    dest, study = Path(out), Path(study).resolve()
    if dest.exists():
        raise FileExistsError("Use a fresh feedback directory: " + str(dest))
    selected = probe_rows(rows, task)
    if digest(source.encode("utf-8")) != parent_sha:
        raise ValueError("Feedback source differs from the selected task parent")
    probes = [inspect_probe(study, task, row, i) for i, row in enumerate(selected)]
    history = list(history)
    scored = [p for p in probes if p["scored"]]
    stage_counts = []
    for query in TARGETS[task]:
        for n in range(1, 6):
            counts = Counter(p["result"].get("process", {}).get("stages", {}).get(query, {}).get("S"+str(n), "UNKNOWN") for p in scored)
            stage_counts.append(dict(target=query, stage=n, **{s: counts[s] for s in STATES}))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".feedback-") as work:
        packet = Path(work) / "packet"
        packet.mkdir()
        src = packet / ("task_" + task + ".py")
        src.write_bytes(source.encode("utf-8"))
        cases, attachments = [], []
        sample=examples(probes)
        if contrast and sample:
            others=[p for p in scored if p["summary"]["slot"]!=sample[0]["summary"]["slot"]]
            def contrast_key(p):
                pref=p["result"]["process"].get("prefix_by_target",{})
                return (bool(p["summary"]["success"]),sum(max(0,i-2) for i in pref.values()),
                        max(pref.values(),default=0),reason_key(p["summary"]["blocking_failure"])!=reason_key(sample[0]["summary"]["blocking_failure"]))
            if others:sample=[sample[0],max(others,key=contrast_key)]
        for number, probe in enumerate(sample, 1):
            result, summary = probe["result"], probe["summary"]
            assets = export_frames(study, packet, probe, number)
            case = dict(summary, official_standard_success=summary["success"], steps=result.get("official", {}).get("steps_taken"),
                        macro_turns=summary["macro"], frame_selection=result.get("frame_selection"), images=assets,
                        process=stage_details(task, result.get("process", {})), nearby_public_measurements=nearby_measurements(probe, assets))
            mark_temporal_panels(assets)
            number_boxes(packet,assets,case["nearby_public_measurements"])
            case["operation_trace"]=operation_trace(probe["events"])
            window=local_file(probe["folder"],"window.json")
            if window.is_file():
                case["evidence_window"]=fields(json.loads(window.read_text(encoding="utf-8")),("selection","before_step","after_step",
                    "event_step","event_kind","operation","status","macro_turn_in_picture","call_used_zero_macros","pictured_motion_preceded_rejection"))
            if probe.get("inspection"):
                trial=probe["inspection"]
                case["inspection_sequence"]={**trial,"moments":[{**m,"pictured_cameras":[a["camera"] for a in assets
                                             if a["step"]==m["step"]]} for m in trial["moments"]]}
            blocker_step = (summary["blocking_failure"] or {}).get("step")
            case["cameras_at_blocking_step"] = ([a["camera"] for a in assets if a["step"] == blocker_step]
                                                if blocker_step is not None else None)
            case["macro_commands"] = commands(probe)
            assets=pack_temporal_panels(packet,number,assets,case["nearby_public_measurements"])
            case["images"]=assets
            cases.append(case)
            attachments.extend(assets)
        body = {
            "schema": "air5023-rsi-feedback-v2", "feedback_scope": SCOPE, "task": task,
            "selected_bundle": parent, "parent_sha256": parent_sha, "source_file": src.name,
            "frozen_model": "DeepSeek-V4.1-Flash", "public_contract": public_contract(),
            "task_instruction": next((p["result"]["instruction"] for p in scored if p["result"].get("instruction")), ""),
            "macro_limit": 25 if task == "long" else 15, "scores_from": "frozen-v0" if baseline else "selected task parent",
            "actually_scored_cases": len(scored), "official_summary": official_summary(probes, task),
            "stage_counts": stage_counts, "first_failure_histogram": histogram(probes, "first_failure"),
            "chronological_first_failure_histogram": histogram(probes, "chronological_first_failure"),
            "blocking_failure_histogram": histogram(probes, "blocking_failure"), "per_probe": [
                dict(p["summary"],operation_trace=operation_trace(p["events"])) for p in probes],
            "diagnostic_convention": "P slots are anonymous probe ordinals. first_failure comes from the frozen scorer. chronological_first_failure and first_failure_disposition describe the earliest recorded incident. blocking_failure is the unresolved public observation after checking later measured passes. UNKNOWN includes missing views or measurements. FAIL is a negative measured process check. grip_observation.contact records a confirmation decision; a null wrist reading signals an unavailable view. A standard official success has no blocking failure.",
            "image_coordinates": CAMERA_CONTRACT, "examples": cases, "attachments": attachments,
            "example_selection": "Median-progress case for each of the two most frequent distinct failures. Package-reading failures with and without target-matching partial text form distinct strata. A successful comparison can fill a remaining slot.",
            "recent_patch_history": public_history(history, task), "history_rounds_omitted": max(0, len(history) - HISTORY_LIMIT),
        }
        (packet / "feedback.json").write_text(json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        packet.rename(dest)
    return body
