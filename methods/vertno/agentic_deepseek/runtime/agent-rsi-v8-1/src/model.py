"""Generate the four zero-demonstration programs once, at the previous Flash/high setting."""
import json
from run_v8 import HERE, ROOT, setup


def manual():
    return {
        "convention":"All positions and displacements use world coordinates in metres (+z up); rot_aa is an absolute 3D axis-angle vector in radians. "
                     "All perception comes from the robot's calibrated RGB-D cameras and finger/arm encoders. Object IDs are local to one episode. "
                     "A visible object's center is an estimate from points, not privileged simulator state.",
        "program":"Each module defines def run(api, skills, task_meta). Call skills only. Public input task_meta contains instruction, max_macro_turns, "
                  "standard_steps and extended_steps. Booleans report tool outcomes; the official environment can stop a successful episode mid-action.",
        "budget":"Motion and jaws each cost one macro regardless of motor steps. Single-object and drawer tasks allow 15; two-object tasks 25. "
                 "High-level actions charge every movement, including continuing at a reached-nearby waypoint after the servo's step cap. Passive reads are free. Wrist inspections can move the arm. "
                 "Use a measured pose and named objects; do not hardcode task/world coordinates, episode IDs or seeds.",
        "observations":{
            "detect_3d(query,camera='agentview')":"Passive. List of visible candidates with id,label,score,center_xyz,min_xyz,max_xyz,size_xyz,top_z,surface_z,rim_points_xyz,source_step. "
                "Fixed camera also caches static container geometry. camera may be wrist. Product category candidates can be unverified: check verified_product. "
                "Drawer/cabinet candidates can include front_normal_xy and middle_handle.",
            "locate(query,between=(),exclude=())":"Passive. A grounded id or None. Product names require observed identity evidence; 'can' alone doesn't identify a product.",
            "rank_between(target_query,first_query,second_query)":"Passive joint geometric grounding. If status=='accepted', target_id,first_id,second_id are corresponding grounded IDs.",
            "read_package(cand_id=None,query=None,side='auto')":"Queries 'alphabet soup' or 'tomato sauce'. Verified package reading from registered RGB-D and OCR/VLM; can move the wrist. "
                "Returns dict verified,id,matched_query,ocr_text (may be None),macros_used and any measured geometry. A verified ID can be reused.",
            "look_closer(query,exclude=())":"Actively seek package identity; returns a verified id or None.",
            "propose_grasps(obj_or_xyz,kind='auto')":"Passive. Provide an ID or a unique 3-D center. Returns zero to six alternatives with grasp_xyz, pre_xyz, rot_aa, approach_dir, "
                "min_opening_m and source. kind may be rim, can or handle. The alternatives include depth geometry and available GraspGen approaches; different named sources are not guarantees.",
            "robot_state()":"Passive. eef_xyz,eef_quat (xyzw),eef_aa,opening_m,step,macros_used,macros_remaining.",
            "hand_state()":"Adds state empty/held/uncertain and track_id for high-level grasps. Raw-coordinate grasps do not automatically register semantic ownership.",
            "last_status()":"Passive most recent tool receipt, including entry arguments, start/end step, macros used and motion_residuals. "
                "Each residual gives subphase, measured and target position (world metres), position_error_mm, rotation_error_rad and jaw_opening_mm. "
                "If the environment ends mid-call, its terminal receipt preserves arguments and the native outcome.",
        },
        "motion":{
            "move_to(xyz,rot_aa=None,yaw=None,orientation='top_down')":"One macro to xyz holding the current jaw command. orientation may be top_down or keep; front takes a world yaw. "
                "Explicit rot_aa overrides both. Returns dict ok,issued,actual eef_xyz,eef_aa,opening_m,step,macros_remaining and, on motion, residual_m,angle_rad. "
                "ok means within 12 mm and 0.08 radians. Targets must be within the observed tabletop workspace.",
            "move_delta(dxyz,drpy=None)":"One macro world displacement from the measured hand, keep rotation or apply relative world Euler xyz rotation.",
            "open_gripper() / close_gripper()":"One macro each, returns measured opening_before_m/opening_after_m and pose.",
        },
        "composed":{
            "pick(track_id,kind,approach_m=.085,lift_m=.115,grasp_rank=None)":"Boolean. Depth-derived grip: kind rim or can. Reach an overhead pregrasp, descend, close then lift. "
                "Checks measured finger opening after lift, a usable contact signal but not proof of object identity. Records apparent ownership for place. "
                "After failure, a new pick tries the next geometric option unless a rank is supplied. recover_grasp(track_id) reopens an unverified hand.",
            "place(track_id,container_id,avoid=(),reserve_slot=False,clearance_m=.09,drop_gap_m=.04)":"Boolean. Requires a high-level grasp. Uses earlier observed container center and rim; "
                "moves overhead with the measured grasp offset, descends, opens, then withdraws. Avoid accepts already deposited ids. reserve_slot reserves room for another item. "
                "No repeat sight of the basket floor is required while the hand blocks the view.",
            "open_drawer(approach_m=.075,trial_m=.016,travel_m=.18,pull_steps=2)":"Boolean. Identifies a middle bar and cabinet normal from depth. Approaches, closes, "
                "pulls in the measured direction using pull_steps segments (1..5), then opens and withdraws. A missed approach/contact can retract and try another measured bar patch. "
                "trial_m is a legacy compatibility argument, not a distinct pull.",
            "pick_at(grasp_xyz,approach_dz=.085,lift_dz=.115,rot_aa=None,yaw=None,min_opening_m=.003)":"Raw grasp. Returns dict ok, reached_lift, observed_closed_m, "
                "observed_lifted_m, reason. For raw grasps use place_at or direct movements; inspect actual opening and object motion where visible.",
            "place_at(target_xyz,transit_z=None,drop_dz=.04,retreat_dz=.095,rot_aa=None,yaw=None)":"Raw action for an explicitly chosen hand location. Absolute release hand height is "
                "target_xyz[2]+drop_dz. Applies no implicit horizontal object offset. Optional rise, transfer, descent, open, withdraw.",
            "pull_linear(handle_xyz,pull_dir_xy,approach_dist=.075,pull_dist=.18,steps=2,rot_aa=None)":"Raw horizontal pull; handle_xyz is a desired hand contact pose and pull_dir_xy points outward.",
        },
        "python":"Named functions, if/for, tuple unpacking including _, subscripts, dict.get, local list append/sort/reassignment, and arithmetic. "
                 "String methods lower, upper, strip, split, startswith, endswith; math is available (sin,cos,atan2,sqrt,hypot,radians,degrees,pi). "
                 "Builtins: abs,all,any,bool,dict,enumerate,float,int,isinstance,len,list,max,min,next,range,reversed,round,sorted,str,sum,tuple,zip. "
                 "Bounded comprehensions and simple pure sorting keys are supported. No imports, external IO, simulation internals or while. "
                 "Read user-facing records through fields rather than attributes. Keep search bounded by the real macro budget."
    }


def complete(folder,body,images=None,inventory=None):
    release,common=setup()
    import cloud_v6,deepseek_v2
    return cloud_v6.complete(folder,body,images or {},inventory or [],deepseek_v2,ROOT/"private/deepseek.key",common/"tools/agent_rsi")


def seed():
    _,common=setup()
    from model_v7 import write
    from evolution_v3 import EMPTY_HELPER
    from policy_language import review
    spec=json.loads((common/"sources/libero-rsi-bench/protocol/tasks_manifest.json").read_bytes())["tasks"]
    tasks={key.removesuffix("_t0"):{k:rec[k] for k in ("instruction","max_macro_turns","standard_steps","extended_steps")}
           for key,rec in spec.items()}
    body={"purpose":"Author a zero-demonstration code policy with four independent Python modules. Use the shared robot tool manual. "
          "No prior rollouts, tutorials or task solution examples are supplied. Achieve the instructions in the simulated robot's real macro budget.",
          "tasks":tasks,"tools":manual(),"output":"Return one JSON object with exactly four keys spatial, object, goal, long. "
          "Each value is the complete executable Python source string defining run(api, skills, task_meta). No markdown or explanation."}
    result=complete(ROOT/"model/seed",body)
    def parse(record):
        if record["finish_reason"]!="stop":raise ValueError("Incomplete generation")
        raw=record["text"].lstrip()
        value,end=json.JSONDecoder().raw_decode(raw)
        tail=raw[end:].strip()
        if tail and tail!="</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>":
            raise ValueError("Unexpected characters after completed JSON")
        if not isinstance(value,dict) or set(value)!=set(tasks):raise ValueError("Expected four task/source pairs")
        return {k:{"task":review(v),"helper":EMPTY_HELPER} for k,v in value.items()}
    try:sources=parse(result)
    except (ValueError,SyntaxError,TypeError) as e:
        # Static-only repair before simulation, no resampling on a score.
        sources=parse(complete(ROOT/"model/seed-static-repair",{**body,"previous_source":result["text"],
                                "static_issue":str(e),"repair_scope":"Correct only the reported static interface or syntax error; preserve policy decisions."}))
    write(ROOT/"model/agent.json",sources)
    print("Frozen four model-authored policies",flush=True)

if __name__=="__main__":seed()
