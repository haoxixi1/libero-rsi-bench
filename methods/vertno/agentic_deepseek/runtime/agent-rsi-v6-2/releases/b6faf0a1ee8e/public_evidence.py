"""Condense recorder observations; unknown is carried explicitly, never filled from private truth."""
from collections import Counter
from placement_receipt import historical_place

def selected(mapping, keys):
    return {k:mapping[k] for k in keys if mapping.get(k) is not None}

def receipts(row):
    return [e for e in row["events"] if e["kind"]=="skill_receipt"]

def failed(e):
    if e["operation"] in ("holding","in_container","container_report","last_status","candidates","grasp_options"):
        return False
    return e["status"] not in ("ok","accepted","corroborated")

def brief_call(e):
    d={"step":e["end_step"],"op":e["operation"],"status":e["status"],"macros":e["macros_used"]}
    if e.get("query"):
        d["target"]=e["query"]
    if e.get("reason"):
        d["reason"]=e["reason"]
    return d

def holding(calls, events):
    value=None
    for c in calls:
        op=c["operation"]
        if op=="pick":
            value=True if c["result"] is True else None
        elif op in ("recover_grasp","place") and c["result"] is True:
            value=False
        elif op=="holding" and c["result"] is True:
            value=True
        elif op=="place" and not c["result"] and historical_place(c)["transport_started"] is not False:
            value=None
    # Some native successes censor the outer call after a release. Require direct observed release.
    releases=[e for e in events if e["kind"]=="release" and e.get("gripper_opened") is True]
    manip=[c["end_step"] for c in calls if c["operation"] in ("pick","place","recover_grasp")]
    if releases and releases[-1]["step"]>=max(manip,default=-1):
        value=False
    return value

def lift_measurements(events):
    out=[]
    for e in events:
        if e["kind"]!="lift" or not ("object_before_xyz" in e and "object_after_xyz" in e):
            continue
        def rise(k):
            a,b=e.get(k+"_before_xyz"),e.get(k+"_after_xyz")
            return round((b[2]-a[2])*1000,1) if a is not None and b is not None else None
        out.append({"step":e["step"],"object_mm":rise("object"),"hand_mm":rise("eef"),
                    "jaw_mm":round(1000*e["opening_m"],1) if e.get("opening_m") is not None else None,
                    "contact_verified":e.get("contact_verified")})
    return out

def drawer_measurements(events):
    out=[]
    for e in events:
        if e["kind"]!="drawer_motion":
            continue
        xyz,axis=e.get("relative_xyz") or [],e.get("outward_unit")
        if len(xyz)<2 or axis is None:
            continue
        mm=round(1000*sum((b-a)*e_i for a,b,e_i in zip(xyz[0],xyz[-1],axis)),1)
        out.append({"step":e["step"],"relative_travel_mm":mm,"released":e.get("released")})
    return out

def compact_place(c):
    p=c.get("placement") or historical_place(c)
    return {k:p.get(k) for k in ("step","single_sites","reserve_slot","two_slot_found","transport_started","limit")
            if k!="limit" or p.get(k) is not None} | selected(p,("scan","next_survey_side"))

def summarize_row(row):
    ev=row["events"]; cs=receipts(row)
    bad=next((c for c in cs if failed(c)),None)
    d={"slot":row["slot"],"official":row["official"],"stages":row["stages"],"macros_used":row["macros"],
       "still_holding":holding(cs,ev),"first_blocker":brief_call(bad) if bad else None}
    if row.get("censored"):
        d["terminal_unverified"]=selected(row["censored"][-1],("stage","reason","terminal_step"))
        if row["macros"]>max((c["macro_after"] for c in cs),default=0):
            d["still_holding"]=None
    if len(row["stages"])==1 and bad:
        d["first_blocker"].pop("target",None)
    process=row.get("first")
    if process and (bad is None or process.get("step")!=bad["end_step"] or process.get("reason")!=bad.get("reason")):
        d["stage_gap"]=selected(process,("step","stage","kind","state","reason"))
    moves=lift_measurements(ev)
    if moves:
        d["lift"]=moves[-1]
    places=[compact_place(c) for c in cs if c["operation"]=="place"]
    if places:
        d["place"]=places[-1]
        d["place"].pop("scan",None)
        if bad and bad["operation"]=="place" and bad["end_step"]==d["place"]["step"] and d["place"].get("limit"):
            d["first_blocker"]["reason"]=d["place"]["limit"]
            d["place"].pop("limit",None)
    if row["task"]=="goal":
        motion=drawer_measurements(ev)
        if motion:
            d["drawer"]=motion[-1]
        last=next((e for e in reversed(ev) if e["kind"]=="drawer_observation" and e.get("reason")),None)
        if last and not last.get("verified"):
            d["handle_view"]=selected(last,("step","reason"))
    if row["task"]=="spatial":
        rank=next((e for e in ev if e["kind"]=="joint_grounding"),{})
        if rank.get("margin") is not None:
            d["rank_margin"]=round(rank["margin"],3)
    for op, field in (("look_closer","named_reads"),("observe_container","surveys")):
        group=[c for c in cs if c["operation"]==op]
        if group:
            if op=="look_closer":
                d[field]={q:[sum(c["status"]=="ok" for c in group if c.get("query")==q),
                             sum(c.get("query")==q for c in group)] for q in sorted({c["query"] for c in group if c.get("query")})}
                if len(row["stages"])==1 and len(d[field])==1:
                    d[field]=next(iter(d[field].values()))
            else:
                d[field]=[sum(c["status"]=="ok" for c in group),len(group)]
    return d

def timeline(row, role):
    cs=receipts(row); ev=row["events"]
    checkpoints=[]
    for c in cs:
        if c["operation"] in ("locate","holding","last_status","in_container","candidates","grasp_options","container_report") and c["status"] in ("ok","unconfirmed","no_candidates"):
            continue
        e=brief_call(c)
        if len(row["stages"])==1:
            e.pop("target",None)
        args=selected(c.get("arguments") or {},("side","grasp_rank","lift_m","travel_m","pull_steps","reserve_slot","clearance_m","drop_gap_m"))
        if args:
            e["args"]=args
        if c["operation"]=="place":
            e["search"]=compact_place(c)
            if e["search"].get("step")==e["step"]:
                e["search"].pop("step",None)
            e["search"].pop("scan",None)
            if e["search"].get("limit"):
                e.pop("reason",None)
            if e["search"]["transport_started"] is False:
                e.pop("args",None)
        checkpoints.append(e)
    for e in lift_measurements(ev):
        checkpoints.append({"event":"test_lift",**e})
    for e in drawer_measurements(ev):
        checkpoints.append({"event":"measured_handle_motion",**e})
    blockers=[e for e in ev if e["kind"]=="grip_recovery" and e.get("safe_to_open") is False]
    if blockers:
        checkpoints.append({"event":"release_safety","safe_to_open":False,**selected(blockers[-1],("step","reason"))})
    if row.get("censored"):
        last=row["censored"][-1]
        checkpoints.append({"event":"unverified_at_native_end","step":last["terminal_step"],
                            "stage":last["stage"],"reason":last["reason"]})
    checkpoints.sort(key=lambda e:(e["step"],int("op" in e)))
    if len(checkpoints)>8:
        checkpoints=[checkpoints[0],*checkpoints[-7:]]
    return {"slot":row["slot"],"policy":role,"official":row["official"],"stages":row["stages"],
            "key_events":checkpoints,"commands":row["macros"],"frames":[]}

def reached(rows):
    counts=Counter()
    for row in rows:
        counts.update(set(c["operation"] for c in receipts(row)))
    return dict(sorted(counts.items()))

def public_diff(before,after):
    if [r["slot"] for r in before] != [r["slot"] for r in after]:
        raise ValueError("Unpaired public change")
    predicates={"official":lambda r:r["official"], "any_S3":lambda r:max(r["stages"].values())>=3,
                "any_S4":lambda r:max(r["stages"].values())>=4}
    delta={}
    for name,test in predicates.items():
        x=[test(r) for r in before];y=[test(r) for r in after]
        delta[name]=[sum(x),sum(y),sum(b and not a for a,b in zip(x,y)),sum(a and not b for a,b in zip(x,y))]
    a,b=reached(before),reached(after)
    crossing={k:[a.get(k,0),b.get(k,0)] for k in sorted(set(a)|set(b))
              if a.get(k,0)!=b.get(k,0) or k in ("pick","place","open_drawer")}
    return {"commands_changed":sum(a["command_hash"]!=b["command_hash"] for a,b in zip(before,after)),
            "out_of":len(before),"outcomes":delta,"episodes_reaching_before_after":crossing}

def history_features(rows):
    scans={};recover=[]; drawer=[]; picks=[]; history={}
    for r in rows:
        cs=receipts(r)
        for c in cs:
            if c["operation"]=="place":
                p=compact_place(c)
                scans.setdefault(r["slot"],[]).append([p["step"],p["single_sites"],p["reserve_slot"],
                                                       p["two_slot_found"],p["transport_started"],c["macros_used"]])
            if c["operation"]=="recover_grasp":
                recover.append((c.get("reason"),c["macros_used"],c.get("result")))
            if c["operation"]=="open_drawer":
                drawer.append((c["macros_used"],c["status"]))
            if c["operation"]=="pick":
                picks.append(c.get("arguments",{}).get("grasp_rank"))
    if scans:
        history["place_calls"]={"columns":["step","single_sites","reserve_slot","two_slot_found","transport_started","call_macros"],"by_slot":scans}
    if recover:
        history["recovery"]={"calls":len(recover),"cleared":sum(res is True for _,_,res in recover),
                             "zero_motion":sum(m==0 for _,m,_ in recover),
                             "support_guard_refusals":sum(why=="the jaws may carry an unsupported object" for why,_,_ in recover)}
    if drawer:
        grouped={}
        for cost,status in drawer:
            grouped.setdefault(status,[]).append(cost)
        history["drawer_macro_costs_by_status"]=grouped
        repeated={}
        for row in rows:
            calls=[c for c in receipts(row) if c["operation"]=="open_drawer"]
            if len(calls)>1 and any(c["macros_used"]>0 for c in calls[:-1]):
                repeated[row["slot"]]=[c["macros_used"] for c in calls]
        if repeated:
            history["retry_after_nonzero_macros"]=repeated
    if picks:
        history["pick_calls_by_rank"]=dict(Counter(str(rank) for rank in picks))
    return history
