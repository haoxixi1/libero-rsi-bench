"""Bounded loopback client for NVlabs/GraspGen's documented msgpack ZMQ REP service.

Launch the upstream client-server/graspgen_server.py in its own environment using
--gripper_config .../checkpoints/graspgen_franka_panda.yml --host 127.0.0.1 --port 5557.
https://github.com/NVlabs/GraspGen/tree/2dd8852e1be60f5f9d277fafcc621835cdf59110/client-server
"""
import hashlib
from pathlib import Path

import numpy as np


class GraspClient:
    def __init__(self, port=5557, timeout_ms=45000):
        self.port, self.timeout_ms = int(port), int(timeout_ms)
        if not 0 < self.port < 65536 or self.timeout_ms <= 0:
            raise ValueError("Invalid GraspGen loopback settings")
        self.metadata = None
        self.seed_episode = None
        self.seed_counts = {}

    def start_episode(self, episode):
        self.seed_episode = str(episode)
        self.seed_counts = {}

    def _request(self, payload):
        import msgpack
        import msgpack_numpy
        import zmq
        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.linger = 0
            socket.sndtimeo = self.timeout_ms
            socket.rcvtimeo = self.timeout_ms
            socket.connect(f"tcp://127.0.0.1:{self.port}")
            socket.send(msgpack.packb(payload, default=msgpack_numpy.encode, use_bin_type=True))
            try:
                data = socket.recv()
            except zmq.Again as exc:
                raise TimeoutError("GraspGen inference/metadata service timed out") from exc
        result = msgpack.unpackb(data, object_hook=msgpack_numpy.decode, raw=False)
        if not isinstance(result, dict) or result.get("error"):
            raise RuntimeError("GraspGen rejected the request: "+str(result.get("error") if isinstance(result,dict) else "invalid response"))
        return result

    def verify_stack(self, config, hashes, previous=None):
        """The upstream service reports the YAML it loaded. Verify that YAML and its two weights locally."""
        from .vision_fingerprint import signature
        config = Path(config).resolve(strict=True)
        info = self._request({"action": "metadata"})
        if (info.get("gripper_name") != "franka_panda" or not info.get("model_name")
                or Path(info.get("gripper_config", "")).resolve() != config
                or previous and info != previous["metadata"]):
            raise ValueError("The live GraspGen model or configuration differs from the selected Franka service")
        signatures = {}
        for name, expected in hashes.items():
            path = config.parent / name
            state = signature(path)
            if previous is None or state != previous["signatures"].get(name):
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b""):
                        digest.update(block)
                if digest.hexdigest() != expected or signature(path) != state:
                    raise ValueError("GraspGen artifact changed: " + name)
            signatures[name] = state
        self.metadata = info
        return {"metadata": info, "files": dict(hashes), "signatures": signatures, "port": self.port}

    def candidates(self, world_points, *, role="object"):
        points = np.asarray(world_points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 32 or not np.isfinite(points).all():
            return []
        if self.metadata is None:
            metadata = self._request({"action":"metadata"})
            if metadata.get("gripper_name") != "franka_panda":
                raise ValueError("GraspGen server must load the Franka Panda checkpoint")
            self.metadata = metadata
        origin = points.mean(axis=0, dtype=np.float64)
        request = {"action":"infer","point_cloud":np.ascontiguousarray(points-origin,dtype=np.float32),
                   "num_grasps":128,"topk_num_grasps":32,"min_grasps":24,"max_tries":3}
        if self.metadata.get("seed_protocol") == "v3-sha256-request-v1":
            from .grasp_seed import grasp_seed
            if self.seed_episode is None:
                raise ValueError("The scorer must bind a public random stream before requesting a grasp")
            index = self.seed_counts.get(role, 0)
            self.seed_counts[role] = index + 1
            request["seed"] = grasp_seed(self.seed_episode, role, index)
        result = self._request(request)
        if "seed" in request and result.get("seed") != request["seed"]:
            raise ValueError("The grasp service did not acknowledge the registered seed")
        poses = np.asarray(result["grasps"], dtype=float)
        scores = np.asarray(result["confidences"], dtype=float)
        if len(scores) == 0:
            return []
        if (scores.ndim!=1 or poses.shape!=(len(scores),4,4) or not np.isfinite(scores).all()
                or not np.isfinite(poses).all() or not np.allclose(poses[:,3,:],[0,0,0,1],atol=1.e-4)
                or not np.allclose(np.swapaxes(poses[:,:3,:3],1,2)@poses[:,:3,:3],np.eye(3),atol=2.e-3)
                or not np.allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=2.e-3)):
            raise ValueError("Unexpected GraspGen output shape or scores")
        world_poses = poses.copy()
        world_poses[:, :3, 3] += origin
        return [(world_poses[i], float(scores[i])) for i in np.argsort(-scores)]

