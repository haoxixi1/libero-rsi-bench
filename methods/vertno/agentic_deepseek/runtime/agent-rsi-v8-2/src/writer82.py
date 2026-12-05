"""Use the same typed tool contract in the policy prompt and in pre-execution feedback."""
from runtime82 import OLD, ROOT, read, write
import sys
sys.path.insert(0, str(OLD/"src"))
import campaign
import packet
from check_tool_results import inspect_program
from small_rsi import reply_object

_old_manual = packet.actual_manual
_old_checked = campaign.checked


def manual():
    result = _old_manual()
    result["python"] += " Do not write import math. The global name math is already bound."
    result["return types"] = {
        "bool": "pick, place, open_drawer, holding, recover_grasp: test the boolean directly.",
        "dict with ok": "pull_linear, move_to, move_delta, open_gripper, close_gripper, pick_at, place_at: "
                        "check result.get('ok'), never if result. An issued attempt can have ok False. "
                        "Its reached pose, remaining macros, and phase report physical progress.",
        "identity and geometry": "read_package: test .get('verified'). rank_between: test .get('status') == 'accepted'. "
                                 "locate and look_closer return an ID or None. detect_3d and propose_grasps return lists. "
                                 "robot_state, hand_state and last_status return information dictionaries.",
    }
    result["drawer measurements"] = (
        "After the hand blocks the cabinet, a previously measured middle handle may still be returned. "
        "A recalled detection has currently_visible=False and source_step; the pose refers to the last valid fit "
        "before gripper contact. Closing or pulling invalidates it. front_normal_xy points from cabinet to the room. "
        "The composed open_drawer uses measured central and lateral bar patches, and can move its open hand outward "
        "and upward after a missed approach. A boolean True from an action certifies its local result only. "
        "Only the benchmark can certify task completion."
    )
    return result


def checked(source):
    warnings = inspect_program(source)
    if warnings:
        raise ValueError("Public API compatibility: " + " ".join(
            "Line "+str(w["line"])+": "+w["message"] for w in warnings))
    return _old_checked(source)


def install():
    packet.actual_manual = manual
    campaign.checked = checked


if __name__ == "__main__":
    install()
    checks = {}
    for name in ("rsi-03-goal", "rsi-04-goal"):
        source = reply_object(read(OLD/"model"/name/"completion.json"))["source"]
        try:
            campaign.checked(source)
        except ValueError as err:
            checks[name] = str(err)
        else:
            raise AssertionError("Expected an interface warning for "+name)
    good = "def run(api, skills, task_meta):\n    r = skills.move_delta([0, 0, 0.03])\n    if r.get('ok'):\n        return skills.open_drawer()\n    return False\n"
    campaign.checked(good)
    assert packet.actual_manual()["return types"] and "Line 95" in checks["rsi-04-goal"]
    write(ROOT/"results/interface-check.json", {"rejected_old_programs": checks, "checked_positive_example": True,
                                              "manual": manual()["return types"]})
