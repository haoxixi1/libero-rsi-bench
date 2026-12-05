"""One sealed seed request and a bounded model edit using the same public tool manual."""
from hashlib import sha256
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap_v7 as boot

def write(path,value):
    from cloud_v6 import write_once
    bits=json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).encode()
    write_once(path,bits)

def manual():
    from prompt_v6 import manual as older,arguments_text,SCORE
    from contract_v6 import language_contract
    import policy_review_v2 as review
    tools=older()
    updates={
      "grasp_options(track_id, kind, approach_m=.055)":"Passive, 0 macros. Up to 3 actually checked grasps with choice, rank, pre_xyz, contact_xyz, width_m. Rim may show azimuth. Re-read options after any motion.",
      "pick(track_id, kind, approach_m=.055, lift_m=.032, grasp_rank=0, choice=None)":"Execute checked grasp and test lift. Provide choice from grasp_options on the current frame with the same track, kind and approach, or use rank 0..2. A false return can leave a closed uncertain hand. Check hand_state and saved action receipt.",
      "place_options(track_id, container_id, avoid=(), reserve_slot=False, clearance_m=.032)":"Passive; requires that same held payload. Up to three distinct measured landing centers at least 24 mm apart with endpoint IK and current support. Returns choice, landing_xy_m, can_resume, route and transit_z_m. An empty list means no offered alternative. The physical sweep, descent and opening are checked again during place.",
      "place(track_id, container_id, avoid=(), reserve_slot=False, clearance_m=.032, drop_gap_m=.016, choice=None, resume=False)":"Transport, lower, confirm release, withdraw. choice is an optional current place_options handle; avoid, reserve_slot, clearance_m must match that read. resume revalidates a previous completed transit at the current measured pose and site. Optional choice omitted uses default site search. A failed placement can leave the object held. reserve_slot requests another footprint of equal size when placing first. Include the first deposited ID in avoid when handling a second item.",
      "hand_state()":"Read only. Dict state is empty, held, uncertain, drawer_attached, release_pending, or unknown, plus track_id, source_step, opening_m, macros_remaining. An uncertain closed grip is not available for another object.",
      "recover_payload(track_id)":"Active guarded recovery of a pending grip; only for that exact object and measured support or verified empty grip. Does not release a verified held object. False means stop or gather legally available evidence.",
      "drawer_options(approach_m=.052)":"Passive. Up to two checked pre/contact poses on the measured middle bar, with choice and offset_on_bar_m. Optional. open_drawer() performs its own registration and checks at execution.",
      "open_drawer(approach_m=.052, trial_m=.016, travel_m=.180, pull_steps=None, choice=None, mode='complete')":"Complete tool approaches the middle handle, tries grip, pulls against cabinet references, checks release, opens and withdraws. Default complete. mode='trial' returns True after one verified coupled trial, leaving drawer_attached; explicitly call advance_drawer() to continue. Optional choice must match this frame and approach_m. travel_m is total extension. pull_steps includes the trial.",
      "advance_drawer()":"Continue only a verified paused drawer trial on the same frame. Passive reads can intervene. Rechecks the same moving handle, anchors, opening and release; no rollback.",
      "last_status()":"Immediately save a receipt after the relevant call. Fields operation, call_id, start_step, end_step, macros_used/remaining, command_issued, reason, tool_return, evidence. evidence may include the transport fraction, points and affected hand/payload volume, or survey movement, new registered view, and support. Passive calls also replace the last receipt. A task can terminate mid-call before Python regains control."
    }
    for k,v in updates.items():
        for old in list(tools):
            if old.split("(")[0]==k.split("(")[0]: tools.pop(old)
        tools[k]=v
    syntax=language_contract(review.public_contract())
    syntax["bounded_option_loop"]="for option in skills.place_options(obj, dest): then option['choice']; likewise grasp_options and drawer_options; direct method calls only. General returned-list variables are not valid for loops. Membership and subscripting are allowed. Never call dict.get(), use 'key' in record."
    args=arguments_text().split("open_drawer takes no target")[0]
    return {"tools":tools,"arguments":args,"language":syntax,"score":SCORE,
            "units":"Meters in world axes, +z up. Reads from the same step do not create a new view. >=12 mm differences can matter to the group position controller. A recognition or target pose is not physically completed motion."}

def send(folder,body,images=None,assets=None):
    import cloud_v6,deepseek_v2
    return cloud_v6.complete(folder,body,images or {},assets or [],deepseek_v2,boot.V7/"private/deepseek.key",
                             boot.BASE/"agent-rsi/tools/agent_rsi")

def seed():
    _,common=boot.setup()
    import deepseek_v2,evolution_v3 as evo
    from cloud_v6 import write_once
    raw,_,_=deepseek_v2.seed_input(common/"sources/libero-rsi-bench",common/"tools/agent_rsi")
    body={"purpose":raw["purpose"],"tasks":raw["tasks"],"manual":manual(),"response":raw["reply"],
          "authoring":"Write four standalone def run(api, skills, task_meta) functions. Each should attempt the physical task including release. Hand/tool observations carry uncertainty; use returned handles. Keep the program small enough to fit its macro budget. A direct default high-level action is legal. No shared helper is needed. JSON must contain only modules."}
    folder=boot.V7/"model/seed"
    record=send(folder,body)
    def parse(record):
        if record["finish_reason"]!="stop":raise ValueError("Incomplete provider completion")
        reply=evo.normalize(deepseek_v2.parse_object(record["text"]))
        modules=deepseek_v2.seed_sources(reply)
        return {t:{"task":src.decode(),"helper":evo.EMPTY_HELPER} for t,src in modules.items()}
    try:sources=parse(record)
    except (SyntaxError,ValueError,TypeError) as exc:
        repair={**body,"previous_authored_output":record["text"],"static_validator_error":str(exc),
                "repair_scope":"Correct syntax or public ABI only. Do not revise the strategy. No rollouts have occurred."}
        sources=parse(send(boot.V7/"model/seed-static-repair",repair))
    write(boot.V7/"model/agent.json",sources)
    return sources

if __name__=="__main__":seed()
