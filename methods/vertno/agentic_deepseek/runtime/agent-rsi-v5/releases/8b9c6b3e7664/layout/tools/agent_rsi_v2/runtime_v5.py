"""Assemble the same public tool interface for the engineering, fixed-Agent and RSI paths."""
from importlib import import_module
from pathlib import Path
import sys

EXTRA_TOOLS = {
    "rank_between(target_query, first_query, second_query)": (
        "Read the current calibrated view and jointly rank three distinct grounded objects. "
        "Read status in the returned dict ('accepted', 'ambiguous', 'unavailable'). "
        "Only accepted provides registered target_id, first_id and second_id. On uncertainty those three are None. "
        "Up to three proposals in candidates carry target_id, first_id, second_id and score. They are hypotheses "
        "until accepted. margin is the observed ranking margin or None. No movement."),
    "inspect_instance(candidate_id, query, side='auto')": (
        "Inspect a visible candidate in a checked empty-hand wrist view. side is auto, left or right. "
        "Returns a dictionary; status is corroborated, unconfirmed or unavailable, with candidate_id, query and reason. "
        "Motion can consume macro turns. This view supplies evidence for grounding; it does not certify product text."),
    "recover_grasp(track_id)": (
        "Try to recover safely after an unconfirmed grip using the actual jaw opening, object/hand displacement "
        "and visible support. Boolean true means the grip is safely cleared. Recovery may use macro turns."),
}
SIGNATURES = {"rank_between": (3, ("target_query", "first_query", "second_query")),
              "inspect_instance": (2, ("candidate_id", "query", "side")), "recover_grasp": (1, ("track_id",))}
_INSTALLED = None


def install(*, feedback=True):
    global _INSTALLED
    import policy_review_v2 as review
    import policy_v2
    import skill_interface
    import rsi_engine_v2 as engine
    from bowl_v5 import BowlSkillsMixin
    from basket_v5 import BasketSkillsMixin
    from transit_v5 import TransitSkillsMixin
    from plate_v5 import PlateSkillsMixin
    from can_grip_v5 import CanGripSkillsMixin, install_measured_lift
    import skills_v2
    import feedback_v4
    if _INSTALLED is None:
        class SkillsV5(CanGripSkillsMixin, BowlSkillsMixin, PlateSkillsMixin, BasketSkillsMixin, TransitSkillsMixin, skills_v2.Skills):
            pass
        install_measured_lift()
        if str(engine.HERE.parent) not in sys.path:
            sys.path.insert(0, str(engine.HERE.parent))
        # Use one class-identity graph for the private backend (PandaIK, calibration and public Policy).
        entry = import_module(engine.HERE.name + ".policy_v2")
        policy_v2.Skills = SkillsV5
        entry.Policy = policy_v2.Policy
        class InterfaceV5(skill_interface.SkillInterface):
            def _finish(self, name, args, before, turns, result, error=None):
                if not error and name in ("rank_between", "inspect_instance") and isinstance(result, dict):
                    # Use the semantic tool result in both the policy's receipt and the recorder event.
                    sink = self._sink
                    self._sink = None
                    try:
                        super()._finish(name, args, before, turns, result, error)
                    finally:
                        self._sink = sink
                    self._last["status"] = result["status"]
                    self._last["reason"] = result.get("reason")
                    if sink is not None:
                        from copy import deepcopy
                        sink({"kind":"skill_receipt", "step":self._last["end_step"], **deepcopy(self._last)})
                    return
                return super()._finish(name, args, before, turns, result, error)
        policy_v2.SkillInterface = InterfaceV5
        review.METHODS.update(SIGNATURES)
        review.SKILL_METHODS.update(SIGNATURES)
        skill_interface.PUBLIC_OPERATIONS += tuple(name for name in SIGNATURES if name not in skill_interface.PUBLIC_OPERATIONS)
        docs = dict(feedback_v4.SKILLS)
        docs.update(EXTRA_TOOLS)
        grasp_key = next(k for k in docs if k.startswith("grasp_options("))
        docs[grasp_key] += (" For rim grasps inspect rim_azimuth_deg and rim_contact_height_from_lip_m, when available, "
                            "to choose a physically different edge with grasp_rank instead of repeating a missed edge.")
        report_key = next(k for k in docs if k.startswith("container_report("))
        docs[report_key] += (" For a registered basket with a measured floor the report can include one_site, "
                             "two_equal_sites, measured_pairs, registered_wrist_views, landing_limit and next_survey_side. "
                             "A floor may be visible while a given object's footprint lacks a supported landing site. "
                             "A second checked view at next_survey_side may fill missing coverage. Existing cargo and "
                             "measured obstructions must still be respected. Unknown fields can be absent.")
        _INSTALLED = (SkillsV5, docs)
    if feedback:
        import feedback_v5
        feedback_v5.install(_INSTALLED[1])
    return _INSTALLED
