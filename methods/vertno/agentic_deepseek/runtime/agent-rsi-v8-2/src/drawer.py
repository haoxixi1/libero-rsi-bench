"""Short-term RGB-D handle memory and recovery from a failed open-hand approach."""
import numpy as np
from scipy.spatial.transform import Rotation

import skills_v2 as base
from scene import describe, xyz


class DrawerRecovery:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._handle_frame = None
        self._handle_frame_step = None
        self._handle_from_memory = False
        self._drawer_attempt = 0
        self._registered_options = None

    def _drawer_frame(self, scene=None):
        current = super()._drawer_frame(scene)
        self._handle_from_memory = current is None and self._handle_frame is not None
        if current is not None:
            self._handle_frame = current
            self._handle_frame_step = int(self.obs["step"])
        if self._handle_from_memory:
            self._event("drawer_frame_recalled", source_step=self._handle_frame_step)
        return self._handle_frame

    def _action(self, target, rotation, grip, phase):
        result = super()._action(target, rotation, grip, phase)
        if grip > 0 and result.get("issued") and self._handle_frame is not None:
            self._event("drawer_frame_invalidated", phase=phase, source_step=self._handle_frame_step)
            self._handle_frame = None
            self._handle_frame_step = None
            self._handle_from_memory = False
            self._drawer_attempt = 0
            self._registered_options = None
        return result

    def detect_3d(self, query, camera="agentview"):
        rows = super().detect_3d(query, camera)
        if camera != "agentview" or query not in ("middle drawer handle", "drawer handle") or not self._handle_from_memory:
            return rows
        model = self._handle_frame[1]
        memory = describe(model.handle)
        if memory:
            for row in rows:
                row["middle_handle"] = False
            rows.append({**memory, "id": "remembered_middle_handle", "middle_handle": True,
                         "front_normal_xy": model.outward[:2].tolist(), "source_step": self._handle_frame_step,
                         "source": "previous_registered_fit_before_closing", "currently_visible": False})
        return rows

    def propose_grasps(self, obj_or_xyz, kind="auto"):
        cached_id = isinstance(obj_or_xyz, str) and obj_or_xyz == "remembered_middle_handle"
        if kind != "handle" and not cached_id:
            return super().propose_grasps(obj_or_xyz, kind)
        fit = self._drawer_frame()
        if fit is None:
            return []
        model = fit[1]
        if isinstance(obj_or_xyz, str):
            if not cached_id and obj_or_xyz != model.handle["id"]:
                return []
        elif np.linalg.norm(xyz(obj_or_xyz) - base.center(model.handle)) > .04:
            return []
        pose = self._drawer_pose(model)
        rec = self._grasp_record(pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_rotvec(), .002,
                                 "registered_handle", base.center(model.handle)[:2], self._table or 0.)
        rec.update(outward_xy=model.outward[:2].tolist(), source_step=self._handle_frame_step,
                   from_memory=self._handle_from_memory)
        return [rec]

    def _bar_options(self, model):
        points = base.points(model.handle)
        if len(points) < 12:
            return []
        center = base.center(model.handle)
        along = (points - center) @ model.bar
        forward = (points - center) @ model.outward
        cloud = base.rgbd_cloud(self.obs, [model.handle], stride=2)
        cloud = cloud[np.linalg.norm(cloud - center, axis=1) < .24]
        inward = -model.outward - np.array([0., 0., .25])
        options = []
        for q in (.25, .75):
            distance = abs(along - np.quantile(along, q))
            near = distance <= np.quantile(distance, .36)
            front = near & (forward >= np.quantile(forward[near], .65))
            contact = np.median(points[front], axis=0)
            pose = self.cal.pose_at(contact, inward, np.cross(model.bar, inward),
                                    self.obs["eef_quat"], self.obs["gripper_qpos"])
            hits = 0
            for offset in (0., .025, .050, .075):
                sample = pose.copy()
                sample[:3, 3] -= offset * pose[:3, 2]
                hits += int(base.hand_volume(cloud, sample, self.cal, self.cal.maximum_opening_m).sum())
            options.append((hits, q, pose))
        return sorted(options, key=lambda entry: entry[0])

    def open_drawer(self, approach_m=.075, trial_m=.016, travel_m=.18, pull_steps=2, choice=None, mode="complete"):
        fit = self._drawer_frame()
        if fit is None:
            return False
        cabinet, model, handles = fit
        handle = model.handle
        self._remember("middle drawer handle", handle, [h["id"] for h in handles], "height rank and front plane",
                       {"other_handle_ids": list(model.anchors), "anchor_queries": ["lower drawer handle", "upper drawer handle"],
                        "anchor_centers": [next(base.center(h) for h in handles if h["id"] == a) for a in model.anchors],
                        "outward_unit": model.outward, "front_plane_point": model.front_point, "cabinet_id": cabinet["id"]})
        if self._registered_options is None or self._drawer_attempt == 0 and not self._handle_from_memory:
            self._registered_options = [(0, .5, self._drawer_pose(model)), *self._bar_options(model)]
        options = self._registered_options
        while self._drawer_attempt < len(options) and self._available():
            index = self._drawer_attempt
            self._drawer_attempt += 1
            hits, quantile, pose = options[index]
            rotation = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
            target = pose[:3, 3]
            self._event("drawer_measured_option", index=index, bar_quantile=quantile, sweep_hits=hits,
                        target=target, source_step=self._handle_frame_step)
            if index:
                # Move the open wrist above the measured pregrasp before turning into the bar.
                stage = target + approach_m * model.outward + np.array([0., 0., .055])
                stage_result = self._reach(stage, rotation, -1, "drawer_stage_above")
                if not stage_result["ok"]:
                    continue
            result = self.pull_linear(target, model.outward[:2], approach_m, travel_m, pull_steps, rotation)
            if result["ok"]:
                return True
            if not result.get("phase", "").startswith(("drawer_contact", "drawer_approach")):
                return False
            if self.max_turns - self.turns < 3:
                return False
            # Retreat from the measured hand position while holding its actual orientation.
            # A failed approach may never have reached the commanded drawer orientation.
            hand = self.robot_state()
            clearance = xyz(hand["eef_xyz"]) + .05 * model.outward + np.array([0., 0., .045])
            retreat = self._reach(clearance, hand["eef_aa"], -1, "drawer_clear_out_and_up")
            if not retreat.get("issued"):
                return False
            if not retreat["ok"]:
                # An alternate high waypoint is still an open-hand approach from outside.
                # Contact remains gated by the original 12 mm position and angle checks.
                delta = xyz(self.obs["eef_pos"]) - xyz(hand["eef_xyz"])
                if delta @ model.outward <= 0 or delta[2] <= 0:
                    return False
        return False


def install():
    import policy_v2
    if not issubclass(policy_v2.Skills, DrawerRecovery):
        policy_v2.Skills = type("V82SimulatorSkills", (DrawerRecovery, policy_v2.Skills), {})
