"""The production reading order for the zero-shot seed and public, retrospective revisions."""
from contract_v6 import SKILLS_V6, compact, seed_brief

SCORE = ("Native success at the standard cutoff is primary. The extended cutoff is reported separately. "
         "Matched physical progress counts targets reaching S5, S4, then S3 per start. Stages are consecutive "
         "verified checks. Native success can interrupt a running skill before a receipt or S5 verification. "
         "Each arm/jaw command costs one macro and advances simulation. Passive queries cost zero. "
         "Active wrist observations may move the arm. Only the simulator awards native success.")
RECEIPT = ('Save the receipt immediately: holding(), grasp_options() and container_report() each replace it. '
           'last_status() itself reads a copy. Example immediately after the relevant action:\n'
           '    saved = skills.last_status()\n    if "macros_used" in saved:\n        used = saved["macros_used"]\n'
           'In the reports, op/macros/search describe prior trials. In code use operation/macros_used/placement. '
           'Absent or null is unknown. The arm controller has a 12 mm position tolerance. Requested motion and '
           'measured hand/object displacement may differ.')
LEGEND = ("Counts below are starts with a completed receipt; a native end may interrupt a call. "
          "Statuses are observations, not necessarily the physical cause. null = unknown or not measured, 0 = measured zero. "
          "named_reads and surveys give confirmed/attempted. still_holding=null is unknown; holding() false can also mean uncertain. "
          "Grid counts are [tested,edge,support,occupied,obstacle,feasible]. Counts are positions, not object capacity. "
          "unread parameters did not determine that return. For historical first grids, a later unlogged resurvey is unknown. "
          "Image steps are exposures; decision step is listed separately. A zero-motion refusal has no action change to photograph. "
          "A before/after comparison alone cannot prove an untried counterfactual.")

QUERIES=("black bowl","plate","ramekin","alphabet soup","tomato sauce","basket")
PRINTED=("alphabet soup","tomato sauce")
PROPOSALS=QUERIES+("drawer handle","middle drawer handle","cabinet","can","carton")
SPATIAL=("black bowl","plate","bowl","ramekin")
INSPECT=("black bowl","plate","ramekin","basket")
SIDES=("auto","left","right")
BASKET_SIDES=("center","near","far","left","right")
KINDS=("rim","can")
SEGMENTS=("lift","over")


def arguments_text():
    def values(seq):
        return ", ".join(repr(i) for i in seq)
    return "\n".join([
        "Use the following values for each named argument, including when using a local variable.",
        "locate(query): "+values(QUERIES)+".",
        "look_closer(query): "+values(PRINTED)+". Only these labeled packages accept active printed-name verification.",
        "candidates(query): "+values(PROPOSALS)+". Returns candidate evidence, not a registered target ID.",
        "rank_between(target_query, first_query, second_query): three distinct names among "+values(SPATIAL)+".",
        "inspect_instance(candidate_id, query): direct query names accepted by both validator and camera: "+values(INSPECT)+".",
        "look_closer/inspect_instance side: "+values(SIDES)+". observe_container side: "+values(BASKET_SIDES)+".",
        "pick/grasp_options kind: "+values(KINDS)+". carry_segment segment: "+values(SEGMENTS)+".",
        "open_drawer takes no target name or ID. It locates the middle handle internally. All four optional parameters are numeric.",
        "Loops accept literal tuples/lists or range with integer literals. For a returned list, use a bounded literal such as "
        "range(3) and check each index against len(the_list) before indexing. A runtime list or range(len(the_list)) is invalid."])


def manual():
    d=dict(SKILLS_V6)
    def replace(name,description):
        key=next(k for k in d if k.startswith(name+"("))
        d[key]=description
    replace("last_status","Copy the last recorded skill receipt: operation, status, reason, start_step, end_step, macros_used, macros_remaining, result, last_motion. place may add placement (single_sites, two_slot_found, transport_started) and site_searches. Check keys before access.")
    replace("grasp_options","Passive list for a registered object and available hand. Rank is local to source_step; empty may be unavailable or no checked path. pre_xyz/contact_xyz are planned world positions in meters (+z up), not measured contact. Rim options may include rim_azimuth_deg, rim_contact_height_from_lip_m (negative = pad below nearby visible lip).")
    replace("container_report",'Passive dict. seen_floor, radius_m and counts["feasible"] are available only as measured. one_site checks one payload; two_equal_sites assumes equal radii; measured_pairs[peer_id]["two_sites"] uses a measured second item. next_survey_side may be absent. A visible floor alone cannot verify release.')
    replace("inspect_instance","Move an available empty hand to check candidate_id from auto/left/right. Returns dict with status, candidate_id, query, reason. corroborated adds visual evidence without registering a pickable ID; unconfirmed/unavailable leave it unresolved. Does not verify printed identity.")
    return d


def language(rule):
    rule=dict(rule)
    rule["syntax"]=rule["syntax"].partition(" No attributes except")[0]+(
        " Forbidden: imports, access to api, aliases, arbitrary attributes, .get/.append/.items, comprehensions, "
        "unpacking, exceptions, while, nested functions, files, network. Only direct skills.method calls and listed builtins.")
    return rule


def seed(original):
    b=seed_brief(original)
    b.update(format="v6-structured",skills=manual(),allowed_python=language(b["allowed_python"]))
    for k in ("prior_output","static_error","repair_scope"):
        if k in original:
            b[k]=original[k]
    return b


def manual_text(d):
    return "Shared robot interface\n"+RECEIPT+"\n"+"\n".join(k+" : "+v for k,v in d.items())


def render(b):
    if b["skills"]!=manual():
        raise ValueError("The fixed Agent and RSI must use the identical robot manual")
    if "tasks" in b:
        parts=[b["purpose"],"Tasks and budgets\n"+"\n".join(k+" "+compact(b["tasks"][k]) for k in sorted(b["tasks"])),
               SCORE,"Stage checks\n"+compact(b["stage_definition"]),"Progress semantics\n"+compact(b["progress_semantics"]),
               b["shared_helper_contract"]]
        if "static_error" in b:
            parts.append(b["repair_scope"]+"\nStatic error: "+b["static_error"]+"\nPrevious reply:\n"+b["prior_output"])
    else:
        t=b["task"];s=b["sources"];f=b["coverage"]
        parts=["Revise the current parent for "+t["key"]+". Goal: "+t["instruction"]+
               f'. Standard/extended physical steps: {t["standard_steps"]}/{t["extended_steps"]}. Macro cap: {t["max_macro_turns"]}.\n'+b["rules"],
               "Parent to edit, SHA256 "+s["parent_sha256"]+"\n```python\n"+s["parent_source"].rstrip("\n")+"\n```",
               "Bound helper, SHA256 "+s["bound_helper_sha256"]+"\n```python\n"+s["bound_helper_source"].rstrip("\n")+"\n```"]
        if s.get("offered_helpers"):
            for key,source in sorted(s["offered_helpers"].items()):
                parts.append("Available verified helper "+key+"\n```python\n"+source.rstrip("\n")+"\n```")
        parts.extend([SCORE+"\n"+compact(b["stage_definition"]),"Public coverage on eight matched starts, parent\n"+compact(f)+"\n"+LEGEND])
        for c in b["case_timelines"]:
            top={k:c[k] for k in ("stages","official","commands")}
            events="\n".join(compact(e) for e in c["key_events"])
            frames=", ".join(x["file"]+" "+x["camera"]+"@"+str(x["step"])+" (anchor "+str(x["event_step"])+")" for x in c["frames"])
            parts.append(f'Case {c["slot"]}, {c["policy"]}. '+compact(top)+"\n"+events+"\nRGB exposures: "+frames)
        if len({c["slot"] for c in b["case_timelines"]})==1:
            parts.append("Both cases are the same starting layout under different policies. Frequency comes from all eight starts above.")
        rows=["slot | native standard/extended | verified stages by target | macros | holding | first blocked call | measurements"]
        for r in b["public_starts"]:
            data=dict(r);slot=data.pop("slot");extended=data.pop("official");standard=data.pop("standard",extended)
            stages=data.pop("stages");macros=data.pop("macros_used");holding=data.pop("still_holding",None)
            blocker=data.pop("first_blocker",None)
            rows.append(" | ".join([slot,f"{int(standard)}/{int(extended)}",compact(stages),str(macros),compact(holding),
                                   compact(blocker),compact(data)]))
        parts.append("Parent records, all eight starts\n"+"\n".join(rows))
        attempts=[]
        for h in b["prior_public_attempts"]:
            facts=dict(h);lines=facts.pop("actual_edit_excerpts",[])
            attempts.append(compact(facts)+("\n"+"\n".join(lines) if lines else ""))
        parts.append("Earlier public attempts for this task (not the parent unless stated). Native counts [before,after,gained,lost]; physical changes [starts up,starts down].\n"+("\n".join(attempts) or "None."))
    if "tasks" in b:
        rule=("Return one JSON object shaped like the example. Replace each modules value with its complete Python source. "
              "diagnosis (text) and shared_helper (Python source) are optional top-level fields. "
              "Limit each source to 24576 UTF-8 bytes. Do not add required, optional, limits, max_source_bytes or type.")
        example={"modules":{k:"<complete Python source>" for k in sorted(b["tasks"])},"diagnosis":"<optional text>"}
    else:
        rule=("Return one JSON object shaped like the example. Copy this parent SHA and task. "
              "Each old string must match exactly one parent span; give its replacement in new. "
              "Choose the affected expected_stage from S1, S2, S3, S4, S5; S3 below only illustrates the format. "
              "reflection, diagnosis (text) and helper are optional. "
              "For helper, use base_sha256 with source, or use_sha256 for a verified helper. Empty edits require a helper change. "
              "At most 4 edits, 48 changed task lines, 24576 source bytes and 64 changed helper lines. "
              "Do not add required, optional, limits, max_source_bytes or type.")
        example={"task":t["key"],"parent_sha256":s["parent_sha256"],"hypothesis":"<observable prediction>",
                 "expected_stage":"S3","edits":[{"old":"<exact parent span>","new":"<replacement>"}],
                 "reflection":{"alternative":"<other explanation>","falsifier":"<observable contrary result>"}}
    parts.extend([manual_text(b["skills"]),"Permitted Python\n"+arguments_text()+"\n"+compact(b["allowed_python"]),
                  rule+"\nExample JSON output:\n"+compact(example)])
    return "\n\n".join(parts)+"\n"
