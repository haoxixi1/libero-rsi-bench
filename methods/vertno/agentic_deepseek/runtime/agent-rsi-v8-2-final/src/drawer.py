"""Shared drawer observation and actuation, using public RGB-D and joint encoders."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
import skills_v2 as base
from scene import xyz
from surface import depth_points, front_surface


class RevisedDrawer:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._used_patches = set()
        self._drawer_receipt = {}
        self._previous_drawer_axis = None
        self._initial_handle_offset = None
        self._current_relative = None
        self._fit_step = None

    def _drawer_frame(self, scene=None):
        fit = super()._drawer_frame(scene)
        if fit is None or self._handle_from_memory:
            return fit
        if self._fit_step == int(self.obs["step"]) and getattr(self, "_refined_fit", None) is not None:
            self._handle_frame = self._refined_fit
            return self._handle_frame
        cabinet, model, handles = fit
        parts = {h["id"]: h for h in handles}
        anchors = np.asarray([base.center(parts[key]) for key in model.anchors])
        grid = depth_points(self.obs["depth"]["agentview"], self.obs["camera_intrinsics"]["agentview"],
                            self.obs["camera_extrinsics"]["agentview"])
        front = front_surface(grid, anchors, model.outward, [base.points(h) for h in
                              (parts[model.anchors[0]], model.handle, parts[model.anchors[1]])])
        if front is None:
            self._handle_frame = None
            self._handle_frame_step = None
            return None
        outward, plane, count = front
        bar = np.array([-outward[1], outward[0], 0.])
        if bar @ model.bar < 0:
            bar = -bar
        model = replace(model, outward=outward, bar=bar, front_point=plane)
        self._previous_drawer_axis = outward
        self._current_relative = base.center(model.handle) - anchors.mean(axis=0)
        if self._initial_handle_offset is None:
            self._initial_handle_offset = self._current_relative.copy()
        self._fit_step = int(self.obs["step"])
        self._refined_fit = self._handle_frame = (cabinet, model, handles)
        self._event("drawer_front_rgbd", outward=outward, plane_point=plane, support=count,
                    relative_handle=self._current_relative)
        return self._handle_frame

    def _patches(self, model):
        rows = [(None, .5, self._drawer_pose(model)), *self._bar_options(model)]
        return [({.5:"center", .25:"bar_25", .75:"bar_75"}[q], hits, q, pose) for hits, q, pose in rows]

    def propose_grasps(self, obj_or_xyz, kind="auto"):
        recalled = isinstance(obj_or_xyz, str) and obj_or_xyz == "remembered_middle_handle"
        if kind != "handle" and not recalled:
            rows = super().propose_grasps(obj_or_xyz, kind)
            if not rows or "outward_xy" not in rows[0]:
                return rows
        fit = self._drawer_frame()
        if fit is None:
            return []
        model = fit[1]
        if isinstance(obj_or_xyz, str):
            if obj_or_xyz not in (model.handle["id"], "remembered_middle_handle"):
                return []
        elif np.linalg.norm(xyz(obj_or_xyz)-base.center(model.handle)) > .04:
            return []
        result = []
        for name, hits, q, pose in self._patches(model):
            rotation = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
            record = self._grasp_record(pose[:3, 3], rotation, .005, "measured_drawer_bar",
                                        base.center(model.handle)[:2], self._table or 0.)
            record.update(choice=name, bar_quantile=q, sweep_hits=hits, from_memory=self._handle_from_memory,
                          source_step=self._handle_frame_step, outward_xy=model.outward[:2].tolist())
            result.append(record)
        return result

    def _receipt(self, phase, ok, reason, **extra):
        state = self.robot_state()
        displacement = None
        if self._fit_step == state["step"] and self._current_relative is not None:
            displacement = float((self._current_relative-self._initial_handle_offset) @ self._previous_drawer_axis)
        result = {**state, "issued":False, **extra, "phase":phase, "ok":bool(ok), "reason":reason,
                  "handle_displacement_m":displacement}
        self._drawer_receipt = result
        self._event("drawer_receipt", result=result)
        return result

    def pull_linear(self, handle_xyz, pull_dir_xy, approach_dist=.075, pull_dist=.18, steps=2, rot_aa=None):
        direction = np.asarray(pull_dir_xy, dtype=float)
        if (direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < .01
                or type(steps) is not int or not 1 <= steps <= 5 or not 0 < pull_dist <= .35
                or not 0 < approach_dist <= .25):
            return self._receipt("arguments", False, "invalid direction, distance or segment count")
        axis = np.r_[direction/np.linalg.norm(direction), 0.]
        at = xyz(handle_xyz)
        if rot_aa is None:
            pose = self.cal.pose_at(at, -axis, [0., 0., 1.], self.obs["eef_quat"], self.obs["gripper_qpos"])
            rot_aa = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        for phase, target, grip in (("drawer_approach", at+approach_dist*axis, -1),
                                    ("drawer_contact", at, -1), ("drawer_close", at, 1)):
            r = self._reach(target, rot_aa, grip, phase)
            if not r["ok"]:
                return self._receipt(phase, False, r.get("reason", "servo endpoint not reached"), **self._motion(r))
        if r["opening_m"] < .005:
            return self._receipt("drawer_close", False, "fingers closed without a load", **self._motion(r))
        start = xyz(self.obs["eef_pos"])
        for i in range(1, steps+1):
            previous = xyz(self.obs["eef_pos"]).copy()
            target = at+pull_dist*i/steps*axis
            r = self._action(target, rot_aa, 1, "drawer_pull")
            hand = xyz(self.obs["eef_pos"])
            delta = hand-previous
            gain = float(delta @ axis)
            cross = float(np.linalg.norm(delta-gain*axis))
            loaded = r["opening_m"] >= .005
            progressing = bool(r["issued"] and loaded and gain >= .015 and cross <= .035)
            self._event("drawer_loaded_segment", segment=i, measured_hand_progress_m=gain, cross_track_m=cross,
                        gap_m=r["opening_m"], endpoint_reached=r["ok"], continued=progressing)
            if not loaded:
                return self._receipt("drawer_pull", False, "fingers closed during pull", segment=i, **self._motion(r))
            if not r["ok"] and not progressing:
                return self._receipt("drawer_pull", False, "no loaded outward progress", segment=i, **self._motion(r))
        travel = float((xyz(self.obs["eef_pos"])-start) @ axis)
        if not r["ok"] and self._available():
            r = self._action(target, rot_aa, 1, "drawer_pull_finish")
            if r["opening_m"] < .005 or not r["ok"]:
                return self._receipt("drawer_pull_finish", False, "lost grip or endpoint not reached",
                                     measured_hand_travel_m=travel, **self._motion(r))
        elif not r["ok"]:
            return self._receipt("drawer_pull_finish", False, "loaded progress, endpoint unconfirmed", **self._motion(r))
        release = self.open_gripper()
        if release["issued"] and release["opening_m"] > .04 and self._available():
            self._action(target+.045*axis, rot_aa, -1, "drawer_withdraw")
        self._drawer_frame()
        return self._receipt("release", release["issued"] and release["opening_m"] > .04, "release after loaded travel",
                             measured_hand_travel_m=travel, **self._motion(release))

    @staticmethod
    def _motion(row):
        return {k:row[k] for k in ("issued", "residual_m", "angle_rad", "goal_xyz") if k in row}

    def open_drawer(self, approach_m=.075, trial_m=.016, travel_m=.18, pull_steps=2, choice=None, mode="complete"):
        if mode not in ("complete", "trial") or not .005 <= trial_m <= .08:
            return self._receipt("arguments", False, "unsupported mode or trial distance")["ok"]
        if not self._available():
            return self._receipt("budget", False, "no actions remaining")["ok"]
        fit = self._drawer_frame()
        if fit is None and self._previous_drawer_axis is not None:
            hand = self.robot_state()
            away = xyz(hand["eef_xyz"])+.065*self._previous_drawer_axis+np.array([0.,0.,.035])
            self._reach(away, hand["eef_aa"], -1, "drawer_reacquire")
            fit = self._drawer_frame()
        if fit is None:
            return self._receipt("observe", False, "no registered drawer front")["ok"]
        cabinet, model, handles = fit
        self._remember("middle drawer handle", model.handle, [h["id"] for h in handles], "public RGB-D local front",
                       {"other_handle_ids":list(model.anchors), "outward_unit":model.outward,
                        "anchor_queries":["lower drawer handle","upper drawer handle"],
                        "anchor_centers":[next(base.center(h) for h in handles if h["id"] == k) for k in model.anchors],
                        "front_plane_point":model.front_point, "cabinet_id":cabinet["id"]})
        options = self._patches(model)
        if type(choice) is int and 0 <= choice < len(options):
            choice = options[choice][0]
        if isinstance(choice, dict):
            choice = choice.get("choice")
        if choice is not None:
            options = [row for row in options if row[0] == choice]
        else:
            options = [row for row in options if row[0] not in self._used_patches]
        if not options:
            return self._receipt("choice", False, "no untried or matching observed patch")["ok"]
        name, hits, quantile, pose = options[0]
        retry = bool(self._used_patches)
        self._used_patches.add(name)
        rotation = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        target = pose[:3, 3]
        self._event("drawer_measured_option", choice=name, bar_quantile=quantile, sweep_hits=hits,
                    target=target, source_step=self._handle_frame_step)
        if retry and self._available():
            outside = target + approach_m*model.outward + np.array([0.,0.,.04])
            stage = self._reach(outside, rotation, -1, "drawer_stage_above")
            if not stage["ok"] and not stage["issued"]:
                return self._receipt("drawer_stage_above", False, "outside waypoint unavailable", **self._motion(stage))["ok"]
        r = self.pull_linear(target, model.outward[:2], approach_m, trial_m if mode == "trial" else travel_m,
                             1 if mode == "trial" else pull_steps, rotation)
        self._drawer_receipt.update(choice=name, mode=mode)
        return bool(r["ok"])


def install():
    import policy_v2
    original = policy_v2.Skills
    if not issubclass(original, RevisedDrawer):
        policy_v2.Skills = type("MeasuredDrawerSkills", (RevisedDrawer, original), {})
    original_interface = policy_v2.SkillInterface
    if not getattr(original_interface, "_with_drawer_receipt", False):
        class Interface(original_interface):
            _with_drawer_receipt = True
            def last_status(self):
                result = super().last_status()
                if result.get("operation") in ("open_drawer", "pull_linear"):
                    result["drawer"] = dict(self._skills._drawer_receipt)
                return result
        policy_v2.SkillInterface = Interface
