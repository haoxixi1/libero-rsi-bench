"""Public Panda coordinates. Meters, world axes, column vectors and xyzw quaternions."""
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if vector.shape != (3,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Expected a finite nonzero 3-vector")
    return vector / norm


def transform(rotation=None, position=(0., 0., 0.)):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def rigid(value):
    m = np.asarray(value, dtype=float)
    return (m.shape == (4, 4) and np.isfinite(m).all()
            and np.allclose(m[3], [0, 0, 0, 1], atol=1e-4)
            and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=2e-3)
            and np.isclose(np.linalg.det(m[:3, :3]), 1., atol=2e-3))


def measured_pose(obs):
    return transform(Rotation.from_quat(obs["eef_quat"]).as_matrix(), obs["eef_pos"])


def rotation_error(desired, measured):
    return Rotation.from_matrix(desired @ measured.T).as_rotvec()


@dataclass(frozen=True)
class GripperCalibration:
    """Distances are model conventions, not scene measurements.

    NVlabs/GraspGen config/grippers/franka_panda.yaml specifies base-to-TCP depth.
    robosuite 1.4.1 grippers/panda_gripper.xml defines grip_site and both pad boxes.
    robots/single_arm.py publishes grip_site position and right_hand orientation:
    the gripper base and finger link's opposite quarter turns cancel at the pads.
    """
    gen_tcp_depth_m: float = .10527314
    site_z_m: float = .097
    pad_z_m: float = .0524 + .056 - .015
    maximum_opening_m: float = .080

    def __post_init__(self):
        if not (0.04 < self.gen_tcp_depth_m < .18 and 0.04 < self.site_z_m < .18
                and 0.04 < self.pad_z_m < .18 and .025 <= self.maximum_opening_m <= .10):
            raise ValueError("Unexpected Panda calibration, check units and model")

    def site_to_pads(self, qpos=(0., 0.)):
        qpos = np.asarray(qpos, dtype=float)
        if qpos.shape != (2,) or not np.isfinite(qpos).all():
            raise ValueError("Expected measured signed left/right finger qpos")
        return np.array([0., qpos.mean(), self.pad_z_m - self.site_z_m])

    def pose_at(self, pad_center, approach, closing, current_quat, qpos=(0., 0.)):
        z = unit(approach)
        close = unit(closing)
        y = unit(close - (close @ z) * z)
        basis = np.column_stack([np.cross(y, z), y, z])
        other = basis @ np.diag([-1., -1., 1.])
        current = Rotation.from_quat(current_quat).as_matrix()
        r = min((basis, other), key=lambda v: np.linalg.norm(rotation_error(v, current)))
        return transform(r, np.asarray(pad_center) - r @ self.site_to_pads(qpos))

    def from_generator(self, world_from_base, current_quat, qpos=(0., 0.)):
        if not rigid(world_from_base):
            raise ValueError("The grasp provider did not return a rigid transform")
        t = np.asarray(world_from_base)
        target_pad = t[:3, 3] + self.gen_tcp_depth_m * t[:3, 2]
        return self.pose_at(target_pad, t[:3, 2], t[:3, 0], current_quat, qpos)

    def pad_center(self, site_pose, qpos=(0., 0.)):
        return site_pose[:3, 3] + site_pose[:3, :3] @ self.site_to_pads(qpos)


def _numbers(value, default):
    return np.fromstring(value, sep=" ") if value is not None else np.asarray(default, dtype=float)


class PandaIK:
    """Numerical IK from the installed robot's static MJCF and public joint readings.

    The mount is inferred from the current public hand pose, so task-specific base
    or object coordinates never enter this calculation. This is an endpoint /
    joint-limit filter. The observed scene and the servo supply separate checks.
    """
    def __init__(self, robot_xml):
        root = ET.parse(robot_xml).getroot()
        def path_to_hand(node, parents):
            path = parents + [node]
            if node.get("name") == "right_hand":
                return path
            for child in node.findall("body"):
                found = path_to_hand(child, path)
                if found:
                    return found
            return None
        chain = None
        for top in root.findall("./worldbody/body"):
            chain = path_to_hand(top, [])
            if chain:
                break
        if not chain:
            raise ValueError("Static Panda XML has no right_hand body")
        self.chain = []
        limits = []
        for body in chain:
            quat = _numbers(body.get("quat"), [1, 0, 0, 0])
            if any(body.get(k) for k in ("euler", "axisangle", "xyaxes", "zaxis")):
                raise ValueError("Unsupported orientation in Panda asset")
            local = transform(Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix(),
                              _numbers(body.get("pos"), [0, 0, 0]))
            joints = body.findall("joint")
            if len(joints) > 1:
                raise ValueError("Unexpected multi-joint Panda link")
            if joints:
                j = joints[0]
                if j.get("type", "hinge") != "hinge" or j.get("range") is None:
                    raise ValueError("Panda hinge range unavailable")
                axis = unit(_numbers(j.get("axis"), [0, 0, 1]))
                center = _numbers(j.get("pos"), [0, 0, 0])
                limits.append(_numbers(j.get("range"), []))
                self.chain.append((local, axis, center))
            else:
                self.chain.append((local, None, None))
        self.limits = np.asarray(limits)
        if self.limits.shape != (7, 2):
            raise ValueError("Expected seven limited Panda joints")

    @classmethod
    def installed(cls):
        s = find_spec("robosuite")
        if not s or not s.submodule_search_locations:
            raise RuntimeError("Install bench-pinned robosuite to load the public Panda geometry")
        return cls(Path(next(iter(s.submodule_search_locations))) / "models/assets/robots/panda/robot.xml")

    def fk(self, q):
        t = np.eye(4)
        origins, axes = [], []
        for fixed, axis, center in self.chain:
            t = t @ fixed
            if axis is not None:
                origins.append(t[:3, :3] @ center + t[:3, 3])
                axes.append(t[:3, :3] @ axis)
                rot = Rotation.from_rotvec(axis * q[len(axes)-1]).as_matrix()
                t = t @ transform(rot, center - rot @ center)
        return t @ transform(position=(0, 0, .097)), np.array(origins), np.array(axes)

    def feasible(self, goal, obs):
        q = np.asarray(obs.get("joint_pos"), dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or not rigid(goal):
            return False
        # Calibrate current world-from-base using only public joints and public EEF.
        initial, _, _ = self.fk(q)
        world_from_base = measured_pose(obs) @ np.linalg.inv(initial)
        desired = np.linalg.inv(world_from_base) @ goal
        q = q.copy()
        for _ in range(75):
            t, origins, axes = self.fk(q)
            d = desired[:3, 3] - t[:3, 3]
            w = rotation_error(desired[:3, :3], t[:3, :3])
            if np.linalg.norm(d) <= .013 and np.linalg.norm(w) <= .085:
                return True
            jac = np.vstack((np.cross(axes, t[:3, 3] - origins).T, .24*axes.T))
            error = np.r_[d, .24*w]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + .0015*np.eye(6), error)
            q += dq / max(1., np.max(abs(dq))/.17)
            q = np.clip(q, self.limits[:, 0]+.001, self.limits[:, 1]-.001)
        return False

