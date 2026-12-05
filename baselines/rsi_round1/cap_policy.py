"""RGB-D contact-geometry revision for four LIBERO manipulation instructions."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from harness.policy_protocol import ImperativePolicyBase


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
    patch = world[y0:y1, x0:x1]
    low_height = -0.008 if label == "plate" else 0.006
    valid = (np.isfinite(patch).all(axis=2)
             & (patch[..., 2] > table + low_height)
             & (patch[..., 2] < table + 0.38))
    cloud = patch[valid]
    if len(cloud) < 6:
        return None
    # An inset window reduces contamination by adjacent objects in loose boxes.
    if label in ("soup", "sauce", "handle"):
        iy, ix = (y1-y0)//5, (x1-x0)//5
        central = np.zeros_like(valid)
        central[iy:y1-y0-iy, ix:x1-x0-ix] = True
        core = patch[valid & central]
        if len(core) >= 6:
            cloud = core
    point = np.median(cloud, axis=0)
    top = float(np.percentile(cloud[:, 2], 88))
    upper = cloud[cloud[:, 2] >= np.percentile(cloud[:, 2], 70)]
    if label in ("soup", "sauce", "basket", "bowl") and len(upper) >= 5:
        # The visible front wall can dominate the median. Estimate the center
        # from the horizontal extent of the top surface or rim instead.
        bounds = np.percentile(upper[:, :2], [8, 92], axis=0)
        point[:2] = bounds.mean(axis=0)
    result = {"xyz": point.tolist(), "top": top, **detection}
    if label == "bowl" and len(upper) >= 5:
        # Pinch one wall of a wide bowl. Choose an observed rim point near
        # the x-extreme with central y, so the fingers can straddle the wall.
        edge = upper[upper[:, 0] <= np.percentile(upper[:, 0], 20)]
        result["contact_xy"] = edge[np.argmin(abs(edge[:, 1]-point[1])), :2].tolist()
    return result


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
    policy_id = "astra_cap_rsi_round1_contact"
    family = "rsi"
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
        detections = self.detect(obs, labels)
        world, table = scene_points(obs)
        candidates = {}
        for name in labels:
            items = [localize(world, table, det, name) for det in detections[name]]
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
        if kind == "bowl" and selected["plate"] and selected["ramekin"] and candidates["bowl"]:
            mid = (np.array(selected["plate"]["xyz"][:2])+selected["ramekin"]["xyz"][:2])/2
            selected["bowl"] = min(candidates["bowl"],
                                   key=lambda b:np.linalg.norm(np.subtract(b["xyz"][:2], mid)))
        if kind == "drawer" and candidates["handle"] and selected["cabinet"]:
            bx = selected["cabinet"]["box"]
            middle = (bx[1]+bx[3])/2
            selected["handle"] = min(candidates["handle"],
                                     key=lambda h:abs((h["box"][1]+h["box"][3])/2-middle))
        (folder/"perception.json").write_text(json.dumps(
            {"instruction":obs["instruction"],"kind":kind,"table_z":table,
             "candidates":candidates,"selected":selected}, indent=2))
        write_review(folder, "detections", obs, selected)

        def move(x, y, z, grip, phase):
            next_obs = api.move_to(float(x),float(y),float(z),gripper=grip)
            write_review(folder, phase, next_obs)

        if kind == "drawer":
            handle = selected["handle"]
            if handle:
                pos = np.array(handle["xyz"])
            elif selected["cabinet"]:
                cabinet = selected["cabinet"]
                x0, y0, x1, y1 = np.rint(cabinet["box"]).astype(int)
                h, w = world.shape[:2]
                cloud = world[max(y0,0):min(y1,h),max(x0,0):min(x1,w)].reshape(-1,3)
                middle_z = table + 0.5*(cabinet["top"]-table)
                face = cloud[np.abs(cloud[:,2]-middle_z) < 0.012]
                if len(face) < 5:
                    return
                distance = np.linalg.norm(face[:,:2]-obs["eef_pos"][:2], axis=1)
                pos = np.median(face[distance <= np.quantile(distance, 0.2)],axis=0)
            else:
                return
            direction = np.asarray(obs["eef_pos"][:2]) - pos[:2]
            direction /= max(0.001, np.linalg.norm(direction))
            for distance, grip, phase in [(0.065,-1,"approach"),(0.0,-1,"handle"),
                                          (0.0,1,"grasp"),(0.12,1,"pull"),(0.20,1,"pull_end")]:
                xy = pos[:2]+distance*direction
                move(*xy, pos[2], grip, phase)
            return
        dest = selected["plate" if kind == "bowl" else "basket"]
        if not dest:
            return
        dx,dy = dest["xyz"][:2]
        targets = ["bowl"] if kind == "bowl" else ["soup","sauce"] if kind == "two_cans" else ["soup"]
        for i, name in enumerate(targets):
            target = selected[name]
            if not target:
                return
            x,y = target.get("contact_xy", target["xyz"][:2])
            height = max(target["top"]-table,0.025)
            grasp = table + (0.68 if kind == "bowl" else 0.55)*height
            clear = max(grasp+0.13, dest["top"]+0.13)
            z_drop = dest["top"]+0.045
            moves = [(x,y,clear,-1,"approach"),(x,y,grasp,-1,"descend"),
                     (x,y,grasp,1,"grasp"),(x,y,clear,1,"lift"),
                     (dx,dy,clear,1,"transport"),(dx,dy,z_drop,1,"place_attempt"),
                     (dx,dy,z_drop,-1,"release"),(dx,dy,clear,-1,"retreat")]
            for a,b,c,g,phase in moves:
                move(a,b,c,g, f"{i+1}_{phase}")
