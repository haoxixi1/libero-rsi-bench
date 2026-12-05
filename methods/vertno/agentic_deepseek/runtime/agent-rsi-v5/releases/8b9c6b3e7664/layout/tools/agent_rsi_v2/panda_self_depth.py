"""Robot-only depth for the measured Panda pose and published fixed-camera calibration."""
from threading import local
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


DEPTH_TOLERANCE_M = .00075
_THREAD = local()


class PandaSurface:
    """Independent visual model containing only stock Panda meshes. No course environment or task objects."""
    def __init__(self, height, width):
        import mujoco
        from robosuite.models.grippers import PandaGripper
        from robosuite.models.robots import Panda

        robot = Panda()
        robot.add_gripper(PandaGripper())
        ET.SubElement(robot.worldbody, "camera", name="inspection_sensor", mode="fixed")
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(robot.get_xml())
        self.data = mujoco.MjData(self.model)
        self.joints = [int(self.model.joint(f"robot0_joint{i}").qposadr[0]) for i in range(1,8)]
        self.jaws = [int(self.model.joint(f"gripper0_finger_joint{i}").qposadr[0]) for i in (1,2)]
        self.hand = self.model.body("robot0_right_hand").id
        self.site = self.model.site("gripper0_grip_site").id
        self.camera = self.model.camera("inspection_sensor").id
        self.shape = (height,width)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [0,1,0,0,0,0]
        self.options.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.renderer.enable_depth_rendering()

    def render(self, obs):
        self.data.qpos[self.joints] = obs["joint_pos"]
        self.data.qpos[self.jaws] = obs["gripper_qpos"]
        self.mj.mj_forward(self.model,self.data)
        base_hand = self.data.xmat[self.hand].reshape(3,3)
        world_hand = Rotation.from_quat(obs["eef_quat"]).as_matrix()
        world_base = world_hand @ base_hand.T
        # robosuite publishes the grip site's position and the right-hand body's orientation.
        translation = np.asarray(obs["eef_pos"]) - world_base @ self.data.site_xpos[self.site]
        camera = np.asarray(obs["camera_extrinsics"]["agentview"])
        k = np.asarray(obs["camera_intrinsics"]["agentview"])
        self.model.cam_pos[self.camera] = (camera[:3,3]-translation) @ world_base
        # The course mirrors the calibrated CV X axis. All three resulting axes are opposite OpenGL's.
        gl = world_base.T @ (-camera[:3,:3])
        self.model.cam_quat[self.camera] = Rotation.from_matrix(gl).as_quat()[[3,0,1,2]]
        self.model.cam_fovy[self.camera] = np.rad2deg(2*np.arctan(.5*self.shape[0]/k[1,1]))
        self.mj.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera=self.camera,scene_option=self.options)
        return self.renderer.render()[:,::-1].copy()


def public_panda_surface(shape):
    # A policy worker owns its own EGL context. A new simulator worker cannot inherit that context.
    model = getattr(_THREAD,"model",None)
    if model is None or model.shape != shape:
        model = _THREAD.model = PandaSurface(*shape)
    return model


def self_matches(obs, xyz, robot_depth):
    """Require the same calibrated pixel and depth. Keep foreground, off-image and unknown points."""
    camera = np.asarray(obs["camera_extrinsics"]["agentview"])
    k = np.asarray(obs["camera_intrinsics"]["agentview"])
    pc = (xyz-camera[:3,3]) @ camera[:3,:3]
    valid = np.isfinite(pc).all(axis=1) & (pc[:,2]>.02) & (pc[:,2]<3.)
    ids = np.flatnonzero(valid)
    uv = pc[ids,:2] / pc[ids,2,None] * [k[0,0],k[1,1]] + k[:2,2]
    ij = np.rint(uv).astype(int)
    h,w = robot_depth.shape
    inside = ((ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
              & (np.max(np.abs(uv-ij),axis=1)<.002))
    ids,ij=ids[inside],ij[inside]
    z = robot_depth[ij[:,1],ij[:,0]]
    result = np.zeros(len(xyz),dtype=bool)
    result[ids] = np.isfinite(z) & (z>.02) & (z<3.) & (np.abs(pc[ids,2]-z)<=DEPTH_TOLERANCE_M)
    return result


def wrist_pad_observation(obs, pose, calibration):
    """Confirm both visible fingers against robot-only depth, then measure surfaces between the inner pads."""
    k = obs.get("camera_intrinsics", {}).get("robot0_eye_in_hand")
    if k is None:
        k = obs.get("camera_intrinsics", {}).get("wrist")
    k = np.asarray(k, dtype=float) if k is not None else None
    q = np.asarray(obs.get("gripper_qpos", []))
    depth = np.asarray(obs.get("depth", {}).get("wrist", [])).squeeze()
    if (depth.ndim != 2 or k is None or np.shape(k) != (3,3) or q.shape != (2,)
            or not np.isfinite(q).all() or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0
            or not {"joint_pos", "eef_quat", "eef_pos"} <= obs.keys()):
        return None, {"reason": "missing public wrist calibration or robot observation"}
    # The course records the wrist extrinsics at reset. Reconstruct them at the CURRENT hand pose.
    # robosuite 1.4.1 puts the camera 5 cm along hand X and uses these mirrored CV axes.
    axes = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    eye = np.array([.05, 0., -calibration.site_z_m])
    camera = np.eye(4)
    camera[:3,3] = pose[:3,3] + pose[:3,:3] @ eye
    camera[:3,:3] = pose[:3,:3] @ axes
    render_obs = dict(obs, camera_intrinsics={"agentview": k}, camera_extrinsics={"agentview": camera})
    robot = public_panda_surface(depth.shape).render(render_obs)
    yy, xx = np.indices(depth.shape)
    rays = np.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], np.ones_like(xx)), axis=-1) @ axes.T
    origin = eye - calibration.site_to_pads(q)
    predicted = rays*robot[:,:,None] + origin
    valid = np.isfinite(depth) & (depth>.02) & (depth<.5)
    agreement = valid & (np.abs(depth-robot) <= DEPTH_TOLERANCE_M)
    # Only the separate left/right finger bodies near their distal pads establish calibration.
    near_tips = (abs(predicted[:,:,0])<.013) & (predicted[:,:,2]>-.040) & (predicted[:,:,2]<.012)
    summary = {"finger_pixels": [], "finger_agreement_pixels": []}
    for joint, side in zip(q, (1, -1)):
        local_y = joint - q.mean() + side*.0035
        body = near_tips & (abs(predicted[:,:,1] - local_y)<.009)
        total = int(body.sum())
        agree = int((body & agreement).sum())
        summary["finger_pixels"].append(total)
        summary["finger_agreement_pixels"].append(agree)
        if total<8 or agree<max(8, .50*total):
            return None, dict(summary, reason="measured wrist depth does not corroborate both finger bodies")
    actual = rays*depth[:,:,None] + origin
    # The same pinned MJCF gives each pad 8/4/8 mm half-size, its centre 3.5 mm
    # outside the signed joint reading. The two INNER faces are 0.5 mm inside.
    half_open = abs(q[0]-q[1])/2 - .0005
    between = (abs(actual[:,:,0])<=.008) & (abs(actual[:,:,1])<=half_open) & (abs(actual[:,:,2])<=.008)
    volume = between & valid & ~agreement
    return volume, dict(summary, in_gap_pixels=int(volume.sum()), opening_m=float(abs(q[0]-q[1])))

