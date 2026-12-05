"""Frozen RGB-D Code-as-Policies baseline for four LIBERO manipulation instructions."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label

from harness.policy_protocol import ImperativePolicyBase
from scene_targets import bowl_rim, drawer_orientation, drawer_target, long_can_boxes, plate_bowl_pair, soup_lid_center


QUERIES = {
    "soup": "alphabet soup can. soup can.",
    "sauce": "tomato sauce can. can of tomato sauce.",
    "basket": "woven basket. wicker basket.",
    "bowl": "black bowl.",
    "plate": "flat plate. dish.",
    "ramekin": "small ramekin. small white bowl.",
    "cabinet": "wooden cabinet with drawers.",
    "handle": "drawer handle. drawer knob.",
}


def scene_points(obs):
    depth = np.asarray(obs["depth"]["agentview"]).squeeze()
    v, u = np.indices(depth.shape)
    K = np.asarray(obs["camera_intrinsics"]["agentview"])
    T = np.asarray(obs["camera_extrinsics"]["agentview"])
    camera = np.stack(((u - K[0, 2]) * depth / K[0, 0],
                       (v - K[1, 2]) * depth / K[1, 1], depth), axis=-1)
    world = camera @ T[:3, :3].T + T[:3, 3]
    near = np.linalg.norm(world[..., :2] - np.asarray(obs["eef_pos"][:2]), axis=-1) < 0.72
    z = world[..., 2]
    low = float(obs["eef_pos"][2]) - 0.6
    candidates = z[near & (z > low) & (z < obs["eef_pos"][2] + 0.025) & (depth > 0)]
    if candidates.size == 0:
        raise ValueError("No valid workspace depth samples")
    counts, edges = np.histogram(candidates, bins=np.arange(low, low + 0.64, 0.005))
    table_z = float(edges[int(np.argmax(counts))] + 0.0025)
    return world, table_z


def localize(world, table, detection, label):
    h, w = world.shape[:2]
    x0, y0, x1, y1 = detection["box"]
    x0, x1 = np.clip([int(x0), int(np.ceil(x1))], 0, w)
    y0, y1 = np.clip([int(y0), int(np.ceil(y1))], 0, h)
    if min(x1-x0, y1-y0) < 3 or (x1-x0)*(y1-y0) > 0.65*w*h:
        return None
    cloud = world[y0:y1, x0:x1].reshape(-1, 3)
    low_height = -0.008 if label == "plate" else 0.006
    cloud = cloud[(cloud[:, 2] > table + low_height) & (cloud[:, 2] < table + 0.38)]
    if len(cloud) < 6:
        return None
    point = np.median(cloud, axis=0)
    top = float(np.percentile(cloud[:, 2], 88))
    # Estimate the grasp height from label pixels, excluding adjacent taller objects.
    label_pixels = detection.get("label_pixels")
    if label_pixels is not None:
        rows, cols = label_pixels
        label_z = world[rows, cols, 2]
        label_z = label_z[np.isfinite(label_z) & (label_z > table + 0.006) & (label_z < table + 0.38)]
        if len(label_z) < 8:
            return None
        top = float(np.percentile(label_z, 88))
    return {"xyz": point.tolist(), "top": top,
            **{k: v for k, v in detection.items() if k != "label_pixels"}}


def alphabet_soup_boxes(image):
    """Find the blue label above the gold band in the LIBERO alphabet-soup asset."""
    red, green, blue = np.moveaxis(np.asarray(image, dtype=np.int16), -1, 0)
    blue_label = (blue - red >= 18) & (blue - green >= 6) & (blue >= 33)
    gold_band = (red - green >= 9) & (green - blue >= 9) & (red >= 42) & (red <= 130)
    components, _ = label(blue_label)
    height, width = blue.shape
    boxes = []
    for index, (rows, cols) in enumerate(find_objects(components), 1):
        x0, x1, y0, y1 = cols.start, cols.stop, rows.start, rows.stop
        w, h = x1 - x0, y1 - y0
        if not (5 <= w <= 0.15 * width and 3 <= h <= 0.16 * height):
            continue
        label_y, label_x = np.nonzero(components[rows, cols] == index)
        area = len(label_y)
        if area < max(24, 0.25 * w * h):
            continue
        # The lower band must be contiguous with the blue label, in its central columns.
        center = slice(x0 + w // 4, x1 - w // 4)
        below = gold_band[y1:min(height, y1 + max(3, w // 3)), center]
        if not below.size or below.mean() < 0.22:
            continue
        boxes.append({
            "box": [max(0, x0 - 2), max(0, y0 - w // 3),
                    min(width, x1 + 2), min(height, y1 + max(3, w // 3))],
            "score": float(below.mean()),
            "blue_pixels": int(area),
            "source": "blue_label_and_gold_band",
            "label_pixels": (label_y + y0, label_x + x0),
        })
    return sorted(boxes, key=lambda box: box["blue_pixels"] * box["score"], reverse=True)


def task_kind(instruction):
    words = instruction.lower()
    if "drawer" in words or "cabinet" in words:
        return "drawer", ["cabinet", "handle"]
    if "tomato" in words or "both" in words:
        return "two_cans", ["soup", "sauce", "basket"]
    if "bowl" in words or "ramekin" in words or "plate" in words:
        return "bowl", ["bowl", "plate", "ramekin"]
    return "one_can", ["soup", "basket"]


def write_review(folder, stage, obs, boxes=None):
    folder.mkdir(exist_ok=True, parents=True)
    agent = Image.fromarray(np.asarray(obs["images"]["agentview"], dtype=np.uint8))
    wrist = Image.fromarray(np.asarray(obs["images"]["wrist"], dtype=np.uint8))
    if boxes:
        draw = ImageDraw.Draw(agent)
        for label, obj in boxes.items():
            if obj:
                x0, y0, x1, y1 = obj["box"]
                draw.rectangle((x0, y0, x1, y1), outline="yellow", width=1)
                draw.text((x0, max(0, y0-10)), label, fill="yellow")
    out = Image.new("RGB", (agent.width + wrist.width, max(agent.height, wrist.height)+22))
    out.paste(agent, (0, 22))
    out.paste(wrist, (agent.width, 22))
    ImageDraw.Draw(out).text((5,4), f"{folder.name}  {stage}  step={obs['step']}", fill="white")
    out.save(folder / f"{int(obs['step']):04d}_{stage}.png")


class CapPolicy(ImperativePolicyBase):
    policy_id = "astra_cap_v2_2"
    family = "agentic"
    control_mode = "macro_target_eef"

    def __init__(self):
        super().__init__()
        self.review = Path(os.environ["CAP_REVIEW_DIR"])
        root = Path(os.environ["CAP_HOME"])
        self.worker = subprocess.Popen(
            [str(root/"vision/bin/python"), "-u", str(Path(__file__).with_name("detector_worker.py")),
             str(root/"data/grounding-dino-tiny")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        hello = self.worker.stdout.readline()
        if not hello or not json.loads(hello).get("ready"):
            raise RuntimeError("Grounding DINO startup failed; see run log")

    def act(self, obs_dict):
        action, cost = super().act(obs_dict)
        if self.last_episode_error:
            raise RuntimeError(self.last_episode_error)
        return action, cost

    def detect(self, obs, labels):
        png = io.BytesIO()
        Image.fromarray(obs["images"]["agentview"]).save(png, format="PNG")
        request = {"png":base64.b64encode(png.getvalue()).decode(),
                   "queries":{label: QUERIES[label] for label in labels}}
        self.worker.stdin.write(json.dumps(request) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("Grounding DINO stopped during episode")
        return json.loads(line)

    def run_episode(self, api, task_meta):
        folder = self.review / task_meta["episode_id"]
        obs = api.get_obs()
        write_review(folder, "start", obs)
        kind, labels = task_kind(obs["instruction"])
        if kind == "one_can":
            detections = self.detect(obs, ["basket"])
            detections["soup"] = alphabet_soup_boxes(obs["images"]["agentview"])
        elif kind == "two_cans":
            detections = self.detect(obs, ["basket"])
            detections.update(long_can_boxes(obs["images"]["agentview"]))
        elif kind == "drawer":
            detections = self.detect(obs, ["cabinet"])
            detections["handle"] = []
        else:
            detections = self.detect(obs, labels)
        world, table = scene_points(obs)
        candidates = {}
        for name in labels:
            items = [localize(world, table, det, name) for det in detections[name]]
            if kind == "two_cans" and name == "soup":
                for candidate, detection in zip(items, detections[name]):
                    if candidate is not None:
                        center = soup_lid_center(world, table, detection)
                        if center is not None:
                            candidate.update(xyz=center.tolist(), top=float(center[2]),
                                             source="soup_lid")
            candidates[name] = [obj for obj in items if obj is not None]
        selected = {name:(objs[0] if objs else None) for name,objs in candidates.items()}
        if kind == "two_cans" and selected["soup"] and selected["sauce"]:
            # Select two distinct detections when both language queries match the same can.
            pairs = [(a["score"] * b["score"], a, b)
                     for a in candidates["soup"] for b in candidates["sauce"]
                     if np.linalg.norm(np.subtract(a["xyz"][:2], b["xyz"][:2])) > 0.045]
            if pairs:
                _, selected["soup"], selected["sauce"] = max(pairs, key=lambda p:p[0])
            else:
                selected["sauce"] = None
        drawer = None
        if kind == "bowl":
            selected = plate_bowl_pair(obs["images"]["agentview"], candidates) or dict.fromkeys(labels)
        elif kind == "drawer":
            drawer = drawer_target(obs["images"]["agentview"], world, selected["cabinet"], table, obs["eef_pos"])
            if drawer:
                selected["handle"] = drawer[0]
        (folder/"perception.json").write_text(json.dumps(
            {"instruction":obs["instruction"],"kind":kind,"table_z":table,
             "candidates":candidates,"selected":selected}, indent=2))
        write_review(folder, "detections", obs, selected)

        def move(x, y, z, grip, phase, orientation=None):
            target = [float(x), float(y), float(z)]
            if orientation is None:
                next_obs = api.move_to(*target, gripper=grip)
            else:
                rx, ry, rz = map(float, orientation)
                next_obs = api.move_to(*target, rx=rx, ry=ry, rz=rz, gripper=grip)
            write_review(folder, phase, next_obs)
            with (folder / "actions.jsonl").open("a") as trace:
                trace.write(json.dumps({
                    "phase": phase, "step": next_obs["step"],
                    "target": target, "eef_pos": list(next_obs["eef_pos"]),
                    "gripper_command": grip, "gripper_qpos": list(next_obs["gripper_qpos"]),
                    "eef_quat": list(next_obs["eef_quat"]),
                }) + "\n")
            return next_obs

        if kind == "drawer":
            if not drawer:
                return
            handle, outward = drawer
            pos = np.array(handle["xyz"])
            orientation = drawer_orientation(outward, obs["eef_quat"])
            xy = pos[:2] + 0.145 * outward
            move(*xy, pos[2] + 0.055, -1, "orient", orientation)
            for distance, grip, phase in [(0.145,-1,"approach"),(-0.008,-1,"handle"),
                                          (-0.008,1,"grasp"),(0.09,1,"pull"),(0.20,1,"pull_end")]:
                xy = pos[:2]+distance*outward
                move(*xy, pos[2], grip, phase, orientation)
            return
        dest = selected["plate" if kind == "bowl" else "basket"]
        if not dest:
            return
        destination = np.array(dest["xyz"][:2])
        targets = ["bowl"] if kind == "bowl" else ["soup","sauce"] if kind == "two_cans" else ["soup"]
        for i, name in enumerate(targets):
            target = selected[name]
            if not target:
                return
            x,y = target["xyz"][:2]
            dx,dy = destination
            height = max(target["top"]-table,0.025)
            grasp = table + (0.68 if kind == "bowl" else 0.55)*height
            clear = max(grasp+0.13, dest["top"]+0.13)
            z_drop = dest["top"]+0.045
            rim = None
            if kind == "bowl":
                rim = bowl_rim(world, table, target, obs["eef_quat"])
                if rim is None:
                    return
                center, rim_offset, grasp = rim
                x,y = center + rim_offset
                dx,dy = destination + rim_offset
                z_drop = max(table+0.066,dest["top"]+0.037)
            if kind in ("one_can", "two_cans", "bowl"):
                # The visible blue label is below the rim, so its upper pixels still
                # give a grasp point around the body after the servo settles.
                prefix = str(i+1)
                move(x, y, clear, -1, f"{prefix}_approach")
                for attempt, offset in enumerate((0.0, 0.012), start=1):
                    phase = f"{prefix}_retry" if attempt == 2 else prefix
                    z = max(table + 0.016, grasp - offset)
                    if attempt == 2:
                        if rim is not None:
                            x,y = center - rim_offset
                            dx,dy = destination - rim_offset
                            z = grasp
                        move(x, y, clear, -1, f"{phase}_open")
                    move(x, y, z, -1, f"{phase}_descend")
                    move(x, y, z, 1, f"{phase}_grasp")
                    lifted = move(x, y, clear, 1, f"{phase}_lift")
                    left, right = lifted["gripper_qpos"]
                    # The bowl rim is only a few millimeters thick. A
                    # can-sized opening would reject a successful rim pinch.
                    minimum_gap = 0.003 if rim is not None else 0.014
                    if abs(left - right) >= minimum_gap:
                        break
                else:
                    write_review(folder, f"{prefix}_empty_gripper", lifted)
                    return
                move(dx, dy, clear, 1, f"{prefix}_transport")
                move(dx, dy, z_drop, 1, f"{prefix}_place_attempt")
                move(dx, dy, z_drop, -1, f"{prefix}_release")
                move(dx, dy, clear, -1, f"{prefix}_retreat")
