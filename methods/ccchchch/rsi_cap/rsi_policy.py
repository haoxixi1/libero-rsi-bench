"""Expose the wrist calibration under the same name as the wrist RGB and depth."""
from cap_policy import CapPolicy as FrozenPolicy


class CapPolicy(FrozenPolicy):
    def act(self, obs_dict):
        obs = obs_dict.copy()
        for key in ("camera_intrinsics", "camera_extrinsics"):
            cameras = obs.get(key, {})
            if "wrist" not in cameras and "robot0_eye_in_hand" in cameras:
                obs[key] = {**cameras, "wrist": cameras["robot0_eye_in_hand"]}
        return super().act(obs)
