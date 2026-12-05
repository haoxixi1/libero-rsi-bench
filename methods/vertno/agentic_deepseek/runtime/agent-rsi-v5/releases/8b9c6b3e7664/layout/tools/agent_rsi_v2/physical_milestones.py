"""Measure actual, ordered object manipulation separately from the official task outcome."""
from collections import Counter
from math import dist

from process_eval import TARGETS, between, numeric, vector


def terminal_censoring(official,process,events):
    """The benchmark can terminate a successful macro before post-release images exist."""
    if not isinstance(official,dict) or official.get("success_1_5x") is not True:return []
    terminal=official.get("steps_taken")
    if type(terminal) is not int:return []
    evidence={e.get("query") for e in events if e.get("kind") in ("settled","drawer_settled")
              and type(e.get("step")) is int and e["step"]<=terminal}
    return [{"target":q,"stage":"S5","status":"UNKNOWN","reason":"native_success_stopped_before_release_verification",
             "terminal_step":terminal} for q,states in process.get("stages",{}).items()
            if states.get("S5")=="UNKNOWN" and q not in evidence]


def supported_detachment(event, release):
    """Engineering evidence only. A release and both resting samples must be from the same trial."""
    if (event.get("kind")!="settled" or not release or not release.get("track_id") or not release.get("container_id")
            or any(event.get(k)!=release[k] for k in ("query","track_id","container_id"))
            or event.get("release_step")!=release.get("step")):
        return None
    prior=event.get("prior_support_sample")
    if not isinstance(prior,dict):return None
    old=vector(prior.get("xyz"),3);now=vector(event.get("object_xyz"),3)
    initial=vector(event.get("release_eef_xyz"),3);hand=vector(event.get("retreat_eef_xyz"),3)
    initial_object=vector(event.get("release_object_xyz"),3)
    floor=event.get("container_support_z");old_floor=prior.get("support_z")
    before=release.get("opening_before_m");after=release.get("opening_after_m")
    steps=[release.get("step"),prior.get("step"),event.get("step")]
    if not (all((old,now,initial,hand,initial_object)) and all(type(s) is int for s in steps)
            and steps[0]<=steps[1]<steps[2] and numeric(old_floor) and numeric(floor)
            and abs(old_floor-floor)<=.008 and numeric(before) and between(after,.066,.095)
            and after>before+.002 and between(event.get("gripper_opening_m"),.066,.095)
            and prior.get("local_floor") is True and event.get("local_support_visible") is True
            and event.get("same_id") is True and event.get("released") is True):
        return None
    for value,support in ((prior.get("bottom_interval"),old_floor),(event.get("object_bottom_interval_z"),floor)):
        limits=vector(value,2)
        if not limits or not support-.015<=limits[0]<=limits[1]<=support+.025:return None
    retreat=hand[2]-initial[2];horizontal=dist(old[:2],now[:2]);vertical=abs(old[2]-now[2])
    if retreat<.025 or dist(now,hand)<.030 or horizontal>.014 or vertical>.010 or now[2]-initial_object[2]>.012:
        return None
    return {"query":event["query"],"track_id":event["track_id"],"container_id":event["container_id"],
            "release_step":steps[0],"resting_steps":steps[1:],"post_opening_m":after,
            "retreat_m":retreat,"resting_xy_delta_m":horizontal,"resting_z_delta_m":vertical}


def summarize_physical(rows):
    tasks = {}
    overall = Counter()
    for task, targets in TARGETS.items():
        group = [row["result"] for row in rows if row.get("status")=="scored" and row.get("task")==task]
        counts = Counter()
        histogram = Counter()
        target_counts = {q: {"S3":0,"S4":0,"S5":0} for q in targets}
        for result in group:
            official=result.get("official") or {}
            counts["standard"] += official.get("success_1_0x") is True
            counts["extended"] += official.get("success_1_5x") is True
            prefix = result.get("process",{}).get("prefix_by_target",{})
            units=0
            for q in targets:
                stage=prefix.get(q,0)
                for i in (3,4,5):
                    if stage>=i:
                        target_counts[q]["S"+str(i)]+=1
                        units+=1
            histogram[units]+=1
            overall[units]+=1
            counts["at_least_one"] += units>=1
            counts["at_least_two"] += units>=2
        tasks[task]={"episodes":len(group),"standard":counts["standard"],"extended":counts["extended"],
                     "one_physical_subgoal":counts["at_least_one"],"two_physical_subgoals":counts["at_least_two"],
                     "censored_S5_object_episodes":sum(len(r.get("terminal_censoring",[])) for r in group),
                     "by_object":target_counts,"subgoals_per_episode":dict(sorted(histogram.items())),
                     "max_physical_subgoals":max(histogram,default=0)}
    total={key:sum(v[key] for v in tasks.values()) for key in (
        "episodes","standard","extended","one_physical_subgoal","two_physical_subgoals")}
    return {"totals":total,"tasks":tasks,"subgoals_per_episode":dict(sorted(overall.items())),
            "max_physical_subgoals":max(overall,default=0),"definition":"native task outcomes; per episode count distinct ordered target/stage pairs S3, S4, S5; no perception or positioning actions counted"}
