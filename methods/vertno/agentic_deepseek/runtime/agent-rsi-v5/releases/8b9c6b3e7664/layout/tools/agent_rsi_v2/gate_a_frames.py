"""Read only the two public, previously seen V1 development start-frame archives."""
import hashlib
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile


SCHEMA = "air5023-public-starts-v2"
SPLIT_SALT = "AIR5023-V2-GateA-v1"
TASKS = {
    "spatial_t0": ("black bowl between the plate and the ramekin",),
    "object_t0": ("alphabet soup",),
    "goal_t0": ("middle drawer handle",),
    "long_t0": ("alphabet soup", "tomato sauce"),
}
INPUTS = ("agentview.png", "wrist.png", "geometry.npz", "robot.json")
PHASES = {"training-campaign-10.tar": "10", "training-campaign-diagnosis.tar": "diagnosis"}


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def freeze_split(cases):
    if {c["id"] for c in cases} != {f"dev_{i:03d}" for i in range(100)} or len(cases) != 100:
        raise ValueError("Require exactly the 100 distinct course development starts")
    for task in TASKS:
        rows = [c for c in cases if c["task"] == task]
        if len(rows) != 25:
            raise ValueError("Each of the four tasks needs 25 distinct starts")
        ranked = sorted(rows, key=lambda c: digest((SPLIT_SALT + "|" + c["id"]).encode()))
        for i, row in enumerate(ranked):
            row["split"] = "tune" if i < 15 else "audit"


class DevelopmentDirectory:
    """The server may retain the original public files already packaged into Windows tar archives."""
    def __init__(self, root, phase):
        self.root, self.phase = root, phase

    def extractfile(self, member):
        result = f"runs/campaign/results/{self.phase}/episodes.jsonl"
        pattern = rf"runs/campaign/frames/{self.phase}/[1-9][0-9]*/decisions/s0000/(agentview\.png|wrist\.png|robot\.json|geometry\.npz)"
        if member != result and not re.fullmatch(pattern, member):
            raise ValueError("Only the selected public development starts can be read")
        return (self.root / member).open("rb")

    def has_start(self, trial, case_id):
        return any((self.root / trial).glob(case_id + "_00_start_*.png"))


@contextmanager
def source(archives, name):
    folder = Path(archives)
    phase = PHASES[name]
    if (folder / name).is_file():
        with tarfile.open(folder / name, "r:") as tar:
            yield tar
    elif (folder / "runs" / "campaign" / "frames" / phase).is_dir():
        yield DevelopmentDirectory(folder, phase)
    else:
        raise FileNotFoundError(f"Missing {name} or V1 runs/campaign/frames/{phase} tree under {folder}")


def build_index(archives):
    cases = []
    for name, phase in PHASES.items():
        with source(archives, name) as tar:
            names = tar.getnames() if isinstance(tar, tarfile.TarFile) else None
            with tar.extractfile(f"runs/campaign/results/{phase}/episodes.jsonl") as table:
                lines = list(table)
            for ordinal, line in enumerate(lines, 1):
                entry = json.loads(line)
                case_id, task = entry["episode_id"], entry["task_key"]
                if entry.get("split") != "dev" or task not in TASKS or not re.fullmatch(r"dev_\d{3}", case_id):
                    raise ValueError("Unexpected development record")
                trial = f"runs/campaign/frames/{phase}/{ordinal}/"
                # Independent ID check. The suffix of the thumbnail is never used as an input.
                found = (any(n.startswith(trial + case_id + "_00_start_") for n in names)
                         if names is not None else tar.has_start(trial, case_id))
                if not found:
                    raise ValueError("Archive row is not the recorded trial " + case_id)
                prefix = trial + "decisions/s0000/"
                hashes = {}
                for k in INPUTS:
                    with tar.extractfile(prefix + k) as item:
                        hashes[k] = digest(item.read())
                cases.append(dict(id=case_id, task=task, archive=name, prefix=prefix, sha256=hashes))
    freeze_split(cases)
    return {"schema": SCHEMA, "split_salt": SPLIT_SALT, "cases": sorted(cases, key=lambda x: x["id"])}


def load_index(path):
    data = read(path)
    if data.get("schema") != SCHEMA or data.get("split_salt") != SPLIT_SALT:
        raise ValueError("Unknown public-start index")
    references = [{**r} for r in data["cases"]]
    freeze_split(references)
    if references != data["cases"]:
        raise ValueError("Development split changed")
    for r in references:
        phase = PHASES.get(r["archive"])
        if phase is None or not re.fullmatch(f"runs/campaign/frames/{phase}/[1-9][0-9]*/decisions/s0000/", r["prefix"]):
            raise ValueError("Unexpected public archive member")
        if set(r["sha256"]) != set(INPUTS) or any(not re.fullmatch("[0-9a-f]{64}", d) for d in r["sha256"].values()):
            raise ValueError("Missing public-frame fingerprint")
    return data


def observation(tar, record):
    import numpy as np
    from PIL import Image
    encoded = {}
    for k in INPUTS:
        with tar.extractfile(record["prefix"] + k) as item:
            raw = item.read()
        if digest(raw) != record["sha256"][k]:
            raise ValueError(f"Changed archive input {record['id']}/{k}")
        encoded[k] = raw
    state = json.loads(encoded["robot.json"])
    obs = {k: state[k] for k in ("step", "instruction", "eef_pos", "eef_quat", "gripper_qpos",
                                    "gripper_opening", "joint_pos", "joint_vel") if k in state}
    if obs["step"] != 0:
        raise ValueError("Gate A only uses start frames")
    obs["images"] = {}
    for view in ("agentview", "wrist"):
        with Image.open(BytesIO(encoded[view + ".png"])) as im:
            obs["images"][view] = np.array(im.convert("RGB"))
    with np.load(BytesIO(encoded["geometry.npz"]), allow_pickle=False) as arrays:
        for group in ("depth", "camera_intrinsics", "camera_extrinsics"):
            obs[group] = {view: arrays[group + "_" + view] for view in ("agentview", "wrist")
                          if group + "_" + view in arrays}
    return obs


def drawer_reference(depth, k, camera_to_world, face_pixels, handle_pixel):
    """Independent human-clicked front plane; orient its normal toward the protruding handle."""
    import numpy as np
    depth = np.asarray(depth).squeeze()
    k, camera_to_world = np.asarray(k), np.asarray(camera_to_world)
    if k.shape != (3, 3) or camera_to_world.shape != (4, 4) or depth.ndim != 2:
        raise ValueError("Expected the fixed public depth map and its two camera matrices")
    def world(pixel):
        u, v = pixel
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            raise ValueError("Pixel outside the fixed public camera")
        distance = depth[v, u]
        if not np.isfinite(distance) or not .02 < distance < 3:
            raise ValueError("Missing metric depth at a selected pixel")
        ray = np.linalg.solve(k, [u, v, 1.])
        return camera_to_world[:3,:3] @ (ray * distance) + camera_to_world[:3,3]
    a, b, c = [world(p) for p in face_pixels]
    normal = np.cross(b-a, c-a)
    length = np.linalg.norm(normal)
    if length < .0003:
        raise ValueError("Choose three non-collinear face points at least a few cm apart")
    normal /= length
    if abs(normal[2]) > .35:
        raise ValueError("The selected front is not a nearly vertical cabinet face")
    offset = np.dot(world(handle_pixel)-a, normal)
    if not .003 <= abs(offset) <= .10:
        raise ValueError("No reliable signed protrusion from face to handle")
    return {"outward_unit": (normal if offset > 0 else -normal).tolist(),
            "handle_from_face_m": float(abs(offset)), "face_pixels": face_pixels, "handle_pixel": handle_pixel}
