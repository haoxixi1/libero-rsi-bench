"""Expose public skill results and measured action receipts to both policy families."""
from collections import deque
from copy import deepcopy
from inspect import signature

import numpy as np


PUBLIC_OPERATIONS = ("locate", "look_closer", "holding", "pick", "place", "in_container",
                     "open_drawer", "candidates", "grasp_options", "observe_container", "container_report",
                     "carry_segment")
MOTION_FIELDS = ("status", "reason", "phase", "step", "residual_m", "angle_rad", "ik_checked",
                 "path_clear", "attempt", "goal_xyz", "eef_xyz", "macro_before", "macro_after")
SUCCESS_CODES = {"ok", "arrived", "reached", "selected", "passed", "executed", "accepted", "available", "feasible"}


def public_state(skills):
    obs = skills.obs
    state = {"step": int(obs["step"])}
    xyz = np.asarray(obs.get("eef_pos"), dtype=float)
    if xyz.shape == (3,) and np.isfinite(xyz).all():
        state["eef_xyz"] = xyz.tolist()
    joints = np.asarray(obs.get("gripper_qpos"), dtype=float)
    if joints.shape == (2,) and np.isfinite(joints).all():
        state["gripper_opening_m"] = abs(float(joints[0] - joints[1]))
    return state


class SkillInterface:
    def __init__(self, skills):
        self._skills = skills
        self._sink = skills.observer
        self._events = deque(maxlen=40)
        self._last = {"operation": None, "status": "no_previous_operation", "reason": None}
        skills.observer = self._observe

    def _observe(self, event):
        if event.get("kind") in {"motion_check", "grasp_plan", "grip_recovery", "observation_gap",
                                 "provider_error", "drawer_observation", "inspection_outcome", "placement_trace"}:
            self._events.append(event)
        if self._sink is not None:
            self._sink(event)

    def last_status(self):
        return deepcopy(self._last)

    def __getattr__(self, name):
        if name not in PUBLIC_OPERATIONS:
            raise AttributeError(name)
        method = getattr(self._skills, name)

        def act(*args, **kwargs):
            arguments = dict(signature(method).bind(*args, **kwargs).arguments)
            before = public_state(self._skills)
            turns = self._skills.turns
            self._events.clear()
            try:
                result = method(*args, **kwargs)
            except Exception as exc:
                self._finish(name, arguments, before, turns, None, type(exc).__name__)
                raise
            self._finish(name, arguments, before, turns, result)
            return result
        return act

    def _finish(self, name, args, before, turns, result, error=None):
        skills = self._skills
        after = public_state(skills)
        motions = [v for v in self._events if v["kind"] == "motion_check"]
        motion = {k: motions[-1][k] for k in MOTION_FIELDS if motions and k in motions[-1]}
        query = args.get("query") or skills.names.get(args.get("track_id"), "")
        if name == "open_drawer":
            query = "middle drawer handle"
        track_id = args.get("track_id")
        if not track_id and name in ("locate", "look_closer") and isinstance(result, str):
            track_id = result
        status, reason = "ok", None
        if error:
            status, reason = "exception", error
        elif not result:
            if name in ("candidates", "grasp_options"):
                status, reason = "no_candidates", "No supported candidate at the current observation"
            elif name in ("holding","in_container"):
                status, reason = "unconfirmed", "The requested physical relation is unconfirmed"
            else:
                status, reason = "unconfirmed", "The skill returned without confirming its requested outcome"
            for event in reversed(self._events):
                kind = event["kind"]
                value = event.get("status")
                if kind == "observation_gap":
                    status, reason = "observation_gap", event.get("reason")
                elif kind == "grip_recovery" and event.get("safe_to_open") is False:
                    status, reason = "unsafe_to_release", event.get("reason")
                elif kind in ("motion_check","grasp_plan","drawer_observation","inspection_outcome") and value and value not in SUCCESS_CODES:
                    status, reason = str(value), event.get("reason") or event.get("phase")
                else:
                    continue
                break
            if skills.turns >= skills.max_turns and reason == "The skill returned without confirming its requested outcome":
                status, reason = "macro_budget_exhausted", "No macro turns remain"
        returned = {"count":len(result)} if isinstance(result,(list,tuple)) else result
        data = {"operation":name, "status":status, "reason":reason, "start_step":before["step"],
                "end_step":after["step"], "macro_before":turns, "macro_after":skills.turns,
                "macros_used":skills.turns-turns, "macros_remaining":max(0,skills.max_turns-skills.turns),
                "query":query, "track_id":track_id, "arguments":deepcopy(args), "before":before,
                "after":after, "last_motion":motion or None, "result":returned}
        placement = [e for e in self._events if e["kind"] == "placement_trace"]
        if placement:
            data["placement_trace"] = [{k:v for k,v in e.items() if k not in ("kind","query","track_id")} for e in placement]
        self._last = data
        if self._sink is not None:
            self._sink({"kind":"skill_receipt","step":after["step"],**deepcopy(data)})
