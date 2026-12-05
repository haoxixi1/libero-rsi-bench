"""Describe only observable parts of a registered public trial. No model inference."""
from collections import Counter
import math
import re


SURVEY_REGISTER = "wrist basket outline did not register to the fixed camera"
SURVEY_ROUTE = "no checked path to the requested survey view"
FAILURE_TOOLS = {"locate", "rank_between", "inspect_instance", "observe_container", "look_closer",
                 "pick", "recover_grasp", "carry_segment", "place", "open_drawer"}


def failed_receipt(event):
    operation = event.get("operation")
    if event.get("kind") != "skill_receipt" or operation not in FAILURE_TOOLS or type(event.get("end_step")) is not int:
        return False
    approved = {"rank_between":"accepted", "inspect_instance":"corroborated"}
    value = event.get("result")
    if operation in approved and isinstance(value,dict) and "status" in value:
        return value["status"] != approved[operation]
    return event.get("status") not in (None, "ok","accepted","corroborated")


def measured_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def displacement_mm(event, start, end):
    a, b = event.get(start), event.get(end)
    if all(isinstance(v, (list, tuple)) and len(v) == 3 and all(map(measured_number, v)) for v in (a, b)):
        return [round(1000 * (bv-av), 2) for av,bv in zip(a,b)]
    return None


def basket_samples(events):
    """Repeated observations can share a simulation step. Preserve actual query results separately."""
    counts = {}
    for e in events:
        if e.get("kind") == "camera_candidates" and isinstance(e.get("boxes"), list):
            key = (e.get("source_camera"), e.get("source_step"))
            count = sum(box.get("label") == "basket" for box in e["boxes"])
            counts.setdefault(key, set()).add(count)
    return counts


def public_label(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,60}", value) is not None


def survey_fact(receipt, counts, observed=None):
    step = receipt["end_step"]
    fact = {"step": step, "result": "other_or_unreported"}
    if receipt.get("status") == "ok":
        fact["result"] = "succeeded"
    elif receipt.get("reason") == SURVEY_ROUTE:
        fact["result"] = "view_route_rejected"
    elif receipt.get("reason") == SURVEY_REGISTER or str(receipt.get("reason", "")).startswith("basket survey: "):
        for camera in ("agentview", "wrist"):
            observations = counts.get((camera, step))
            fact[camera + "_basket_counts"] = sorted(observations) if observations else None
        wrist = fact["wrist_basket_counts"]
        if wrist == [0]:
            fact["result"] = "wrist_zero_processed_basket_candidates"
        elif wrist and min(wrist) > 0:
            fact["result"] = "wrist_candidate_present_registration_failed"
        else:
            fact["result"] = "registration_failed_candidate_evidence_unknown"
    if observed:
        status = observed.get("status")
        if public_label(status):
            fact["geometry_status"] = status
        rejected = observed.get("rejected", {})
        if isinstance(rejected, dict):
            fact["rejected_by_geometry_check"] = {k:v for k,v in rejected.items()
                                                  if public_label(k) and type(v) is int and v >= 0}
        for key in ("wrist_basket_candidates","matched_sites","floor_points","floor_z_m","rim_z_m"):
            if measured_number(observed.get(key)):
                fact[key] = observed[key]
    return fact


def describe(events, task=None):
    counts = basket_samples(events)
    surveys, placements, lifts, grip_changes, bowl_checks = [], [], [], [], []
    geometry = {e.get("step"):e["evidence"] for e in events if isinstance(e.get("evidence"),dict)
                and (e.get("query") == "basket" and e.get("kind") == "observation_gap"
                     or e.get("phase") == "survey_geometry" and e.get("kind") == "placement_trace")}
    receipts = [e for e in events if e.get("kind") == "skill_receipt"]
    for e in receipts:
        op, step = e.get("operation"), e.get("end_step")
        if op == "observe_container":
            surveys.append(survey_fact(e, counts, geometry.get(step)))
        if op == "container_report" and isinstance(e.get("result"),dict):
            report = e["result"]
            placement = {key: report[key] for key in ("one_site","two_equal_sites","seen_floor")
                         if key in report and (report[key] is None or type(report[key]) is bool)}
            if placement:
                placements.append(dict(step=step, **placement))
        if op in ("pick", "recover_grasp", "place", "open_drawer"):
            pair = [part.get("gripper_opening_m") for part in (e.get("before") or {}, e.get("after") or {})]
            if any(map(measured_number, pair)):
                grip_changes.append({"operation": op, "step": step, "opening_before_after_mm":
                                     [round(v * 1000, 2) if measured_number(v) else None for v in pair]})
    for e in events:
        if e.get("kind") in ("joint_grounding","rim_choices","instance_inspection","rim_recovery"):
            record = {key:e[key] for key in ("kind","step","status","margin","side")
                      if key in e and (measured_number(e[key]) or public_label(e[key]))}
            choices = e.get("candidates",e.get("options"))
            if isinstance(choices,list):
                record["candidates"] = []
                for row in choices[:3]:
                    kept = {key: row[key] for key in ("rank","score","along_fraction","lateral_fraction",
                                                      "rim_azimuth_deg","rim_contact_height_from_lip_m")
                            if measured_number(row.get(key))}
                    for key in ("target_id","first_id","second_id"):
                        if isinstance(row.get(key),str) and re.fullmatch(r"[aw]\d+",row[key]):
                            kept[key] = row[key]
                    if isinstance(row.get("role_scores"),list) and all(map(measured_number,row["role_scores"])):
                        kept["role_scores"] = row["role_scores"][:3]
                    record["candidates"].append(kept)
            bowl_checks.append(record)
        if e.get("kind") == "lift":
            hand = displacement_mm(e, "eef_before_xyz", "eef_after_xyz")
            obj = displacement_mm(e, "object_before_xyz", "object_after_xyz")
            lifts.append({"step": e.get("step"), "hand_delta_xyz_mm":hand, "object_delta_xyz_mm":obj,
                          "hand_rise_mm":hand[2] if hand else None, "object_rise_mm":obj[2] if obj else None,
                          "opening_mm": round(1000 * e["opening_m"], 2) if measured_number(e.get("opening_m")) else None,
                          "contact_verified": e.get("contact_verified") if type(e.get("contact_verified")) is bool else None})
        if e.get("kind") != "placement_trace":
            continue
        # Counts are exported one branch at a time: summing grid cells across calls double-counts attempts.
        names = {"grid":"examined", "edge":"rejected_edge", "support":"rejected_insufficient_support",
                 "occupied":"rejected_occupied", "obstacle":"rejected_obstacle", "feasible":"feasible_single_payload"}
        raw = e.get("counts") or {}
        placement = {name: raw[k] for k, name in names.items() if type(raw.get(k)) is int and raw[k] >= 0}
        params = ("reserve_slot", "clearance_m", "drop_gap_m")
        unread = [k for k in params if k in (e.get("unread") or [])]
        if placement or unread:
            placements.append({"step": e.get("step"), "counts": placement, "parameters_not_read": unread})
    # Distinguish no read for a requested product from a read of a different package.
    packages = {}
    for product in ("alphabet soup", "tomato sauce"):
        requested = [e for e in receipts if e.get("operation") == "look_closer" and e.get("query") == product]
        readings = [e for e in events if e.get("kind") == "inspection_reading" and e.get("query") == product]
        if requested or readings or task=="long" or (task=="object" and product=="alphabet soup"):
            matches = []
            for event in readings:
                entries = (event.get("evidence") or {}).get("readings") or {}
                matches.extend(read for read in entries.values() if isinstance(read,dict))
            packages[product] = {"completed_inspection_calls":len(requested), "reading_events":len(readings),
                                 "confirmed_calls":sum(e.get("status") == "ok" for e in requested),
                                 "classified_matching_product":sum(r.get("product")==product for r in matches),
                                 "classified_other_named_product":sum(r.get("product") in {"alphabet soup","tomato sauce"}
                                                                     and r["product"]!=product for r in matches),
                                 "unidentified_readings":sum(r.get("product") not in {"alphabet soup","tomato sauce"} for r in matches)}
    first = next((e for e in receipts if failed_receipt(e)), None)
    return {"first_failed_tool": ({"operation":first["operation"], "step":first["end_step"]} if first else None),
            "basket_surveys":surveys, "placement_checks":placements[-3:], "verified_or_attempted_lifts":lifts[-4:],
            "observed_gripper_changes":grip_changes[-4:], "package_inspections":packages,
            "bowl_checks":bowl_checks[-5:]}


def survey_counts(facts):
    return dict(sorted(Counter(s["result"] for row in facts for s in row["basket_surveys"]).items()))
