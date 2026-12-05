"""Compute model-facing summaries from matched public starts and previously executed edits."""
from collections import Counter
from difflib import SequenceMatcher
import json

from brief_v6 import read_public_proposal
from placement_receipt import historical_place
from public_evidence import failed, receipts

GRID = ("grid", "edge", "support", "occupied", "obstacle", "feasible")


def grid_evidence(call):
    scans = call.get("site_searches") or []
    data = call.get("placement") or historical_place(call)
    obs = scans[-1] if scans else data
    counts = obs.get("counts")
    result = {"scan": "last_recorded_search" if scans else data.get("scan", "not_measured")}
    if counts is not None:
        result["grid_counts"] = [counts.get(k) for k in GRID]
    traces = call.get("placement_trace") or []
    if traces:
        result["unread"] = traces[-1].get("unread", [])
    if data.get("next_survey_side"):
        result["next_survey_side"] = data["next_survey_side"]
    return result


def enrich(row, summary):
    calls = receipts(row)
    if row["standard"] != row["official"]:
        summary["standard"] = row["standard"]
    places = [c for c in calls if c["operation"] == "place"]
    if places and "place" in summary:
        summary["place"].update(grid_evidence(places[-1]))
    pick = next((c for c in calls if c["operation"] == "pick" and failed(c)), None)
    if pick is None:
        return
    plans = [e for e in row["events"] if e["kind"] == "grasp_plan"
             and pick["start_step"] <= e["step"] <= pick["end_step"]
             and e.get("track_id") == pick.get("track_id") and isinstance(e.get("options"), list)]
    if not plans:
        summary["grasp_choices"] = None
        return
    plan = next((e for e in reversed(plans) if e.get("phase") == "choose"), plans[-1])
    chosen = plan.get("chosen") or {}
    item = {"step":plan["step"], "n":len(plan["options"]), "chosen":chosen.get("rank")}
    height = chosen.get("rim_contact_height_from_lip_m")
    if height is not None:
        item["pad_vs_lip_mm"] = round(height * 1000, 1)
    summary["grasp_choices"] = item


def first_target(task, rows):
    targets = {"long": "alphabet soup", "object": "alphabet soup", "spatial": "black bowl", "goal": "middle drawer handle"}
    name = targets[task]
    counts = Counter()
    blocked = Counter()
    for row in rows:
        calls = receipts(row)
        if task == "goal":
            relevant = [c for c in calls if c["operation"] == "open_drawer"]
            counts["drawer_receipt"] += bool(relevant)
            counts["native_ended_without_drawer_receipt"] += bool(row["official"] and not relevant)
        else:
            for op in ("look_closer", "pick", "place"):
                matched = [c for c in calls if c["operation"] == op and c.get("query") == name]
                counts[op+"_receipt"] += bool(matched)
                if op in ("pick","place"):
                    counts[op+"_true"] += any(c.get("result") is True for c in matched)
            if task == "long":
                counts["tomato_named_read_receipt"] += any(c["operation"] == "look_closer" and c.get("query") == "tomato sauce" for c in calls)
        bad = next((c for c in calls if failed(c)),None)
        if bad:
            blocked[(bad["operation"],bad["status"])] += 1
    return {"starts":len(rows),"target":name,"completed_by_start":dict(counts),
            "first_failed_receipts":[[a,b,n] for (a,b),n in blocked.most_common()],
            "native_standard":sum(r["standard"] for r in rows), "native_extended":sum(r["official"] for r in rows)}


def public_scores(before, after):
    if [r["slot"] for r in before] != [r["slot"] for r in after]:
        raise ValueError("Public starts are not matched")
    score = {}
    for name,field in (("native_standard","standard"),("native_extended","official")):
        pairs = [(a[field],b[field]) for a,b in zip(before,after)]
        score[name]=[sum(a for a,_ in pairs),sum(b for _,b in pairs),sum(b and not a for a,b in pairs),sum(a and not b for a,b in pairs)]
    stages = {}
    for threshold in (5,4,3):
        change = [sum(v >= threshold for v in b["stages"].values()) - sum(v >= threshold for v in a["stages"].values())
                  for a,b in zip(before,after)]
        stages["S"+str(threshold)] = [sum(x>0 for x in change),sum(x<0 for x in change)]
    score["starts_gaining_losing_targets"] = stages
    return score


def changed_lines(edits):
    """Preserve actual statements in their source order; label separated hunks."""
    excerpts = []
    for edit_index,edit in enumerate(edits or [],1):
        a,b = edit["old"].splitlines(),edit["new"].splitlines()
        for tag,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            for marker, lines, start in (("+",b[k:l],k),("-",a[i:j],i)):
                for pos,line in enumerate(lines,start+1):
                    s=line.strip()
                    if not s or s.startswith("def ") or s in ("return False","return True","else:"):
                        continue
                    if s.startswith(("if ","elif ")) and ("status" in s or "rejected" in s):
                        weight = 5
                    elif "skills.observe_container(" in s or "skills.look_closer(" in s:
                        weight = 4
                    else:
                        weight = 3 if s.startswith(("if ","for ","elif ","while ")) else 2 if "skills." in s else 1
                    excerpts.append((weight,edit_index,marker,pos,line))
    chosen = sorted(excerpts,key=lambda e:(-e[0],e[2]!="+",e[1],e[3]))[:5]
    return [f"edit {i} {sign} {line}" for _,i,sign,_,line in sorted(chosen,key=lambda e:(e[1],e[2]!="+",e[3]))]


def upgrade(body,n,meta,groups,proposals):
    from prompt_v6 import manual, language
    m=meta[n-1];task=m["task"];rows=groups[task,m["parent_phase"]]
    body.update(format="v6-structured",skills=manual(),allowed_python=language(body["allowed_python"]),
                coverage=first_target(task,rows))
    for row,summary in zip(rows,body["public_starts"]):
        enrich(row,summary)
    for case in body["case_timelines"]:
        phase=m["parent_phase"] if case["policy"]=="parent" else case["policy"][:3].lower()+"p"
        row=next(r for r in groups[task,phase] if r["slot"]==case["slot"])
        for event in case["key_events"]:
            if event.get("op")=="place":
                match=next((c for c in receipts(row) if c["operation"]=="place" and c["end_step"]==event["step"]
                            and c["macros_used"]==event["macros"] and (not event.get("target") or c.get("query")==event["target"])),None)
                if match:
                    event["search"].update(grid_evidence(match))
    for history in body["prior_public_attempts"]:
        i=history["round"];past=meta[i-1]
        proposal=read_public_proposal(proposals/f"round-{i:02d}")
        history["actual_edit_excerpts"]=changed_lines(proposal.get("edits"))
        if past["kind"]=="evaluated":
            history["outcomes"]=public_scores(groups[task,past["parent_phase"]],groups[task,f"r{i:02d}p"])
            history["starts_with_completed_receipts"]=history.pop("episodes_reaching_before_after")
        if history.get("actual_edit_excerpts"):
            history.pop("code_changes",None)
    return body
