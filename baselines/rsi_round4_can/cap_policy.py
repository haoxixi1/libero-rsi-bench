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


def project(obs, view):
    depth = np.asarray(obs["depth"][view]).squeeze()
    v, u = np.indices(depth.shape)
    K = np.asarray(obs["camera_intrinsics"][view])
    T = np.asarray(obs["camera_extrinsics"][view])
    camera = np.stack(((u - K[0, 2]) * depth / K[0, 0],
                       (v - K[1, 2]) * depth / K[1, 1], depth), axis=-1)
    world = camera @ T[:3, :3].T + T[:3, 3]
    return world


def scene_points(obs):
    world = project(obs, "agentview")
    depth = np.asarray(obs["depth"]["agentview"]).squeeze()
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



def components(mask):
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        first = remaining.pop()
        todo, group = [first], [first]
        while todo:
            i, j = todo.pop()
            for pixel in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
                if pixel in remaining:
                    remaining.remove(pixel)
                    todo.append(pixel)
                    group.append(pixel)
        if len(group) >= 7:
            yield tuple(np.array(group).T)


def lid_candidates(obs, table, view):
    rgb = np.asarray(obs["images"][view], dtype=float)
    world = project(obs, view)
    z = world[..., 2]
    # Metal lids are dark, weakly saturated, flat and nearly level.
    mask = ((rgb.max(2)-rgb.min(2) < 27) & (rgb.mean(2) > 25)
            & (rgb.mean(2) < 155) & (z > table+.035) & (z < table+.18)
            & (np.abs(np.gradient(z, axis=0)) < .004)
            & (np.abs(np.gradient(z, axis=1)) < .004))
    found = []
    for pixels in components(mask):
        cloud = world[pixels]
        bounds = np.percentile(cloud[:,:2], [3,97], axis=0)
        widths = bounds[1]-bounds[0]
        if min(widths) < .018 or max(widths) > .09 or min(widths)/max(widths) < .50:
            continue
        if np.ptp(np.percentile(cloud[:,2], [5,95])) > .009:
            continue
        center = bounds.mean(0)
        color = np.median(rgb[pixels], axis=0)
        found.append(dict(xyz=[*center, float(np.median(cloud[:,2]))],
                          top=float(np.median(cloud[:,2])), view=view,
                          widths=widths.tolist(), color=color.tolist()))
    return found


def choose_other_lid(lids, initial, boxes):
    if not initial:
        return None
    viable = []
    for lid in lids:
        xy = np.array(lid["xyz"][:2])
        if np.linalg.norm(xy-initial["xyz"][:2]) < .065:
            continue
        if not boxes:
            continue
        distances = [np.linalg.norm(xy-obj["xyz"][:2]) for obj in boxes]
        distance = min(distances)
        if distance > .13:
            continue
        width = lid["widths"]
        color = lid["color"]
        # A round, neutral metal surface, near another language proposal.
        score = distance + .025*(1-min(width)/max(width)) + .001*(max(color)-min(color))
        viable.append((score,lid))
    return min(viable, key=lambda x:x[0])[1] if viable else None


def alternate_soup_lid(obs, lids, initial, proposals):
    """Associate an exposed lid with a partially occluded can in the front view."""
    if initial is None:
        return None
    camera = np.asarray(obs["camera_extrinsics"]["agentview"])
    intrinsics = np.asarray(obs["camera_intrinsics"]["agentview"])
    anchor = np.array(initial["xyz"][:2])
    candidates = []
    for lid in lids:
        xyz = np.array(lid["xyz"])
        widths = lid["widths"]
        if (np.linalg.norm(xyz[:2] - anchor) < .065 or min(widths) < .7 * max(widths)
                or abs(lid["top"] - initial["top"]) > .035):
            continue
        local = (xyz - camera[:3, 3]) @ camera[:3, :3]
        if local[2] <= 0:
            continue
        pixel = intrinsics @ local
        u, v = pixel[:2] / pixel[2]
        for proposal in proposals:
            x0, y0, x1, y1 = proposal["box"]
            # The front object's side can own the depth inside the language box.
            # A round lid immediately above it can still belong to the rear can.
            if x0 <= u <= x1 and y0 - .6 * (y1-y0) <= v <= y1:
                candidates.append((proposal["score"], lid, [float(u), float(v)]))
                break
    if not candidates:
        return None
    _, best, pixel = max(candidates, key=lambda item: item[0])
    if any(np.linalg.norm(np.array(lid["xyz"][:2]) - best["xyz"][:2]) > .03
           for _, lid, _ in candidates):
        return None
    return dict(best, agentview_pixel=pixel)


def drawer_geometry(obs, world, cabinet, table):
    if not cabinet:
        return None
    rgb = np.asarray(obs["images"]["agentview"], dtype=float)
    v,u = np.indices(rgb.shape[:2])
    x0,y0,x1,y1 = cabinet["box"]
    z = world[...,2]
    metal = ((u>=x0-6)&(u<=x1+6)&(v>=y0)&(v<=y1)
             & (rgb.max(2)-rgb.min(2)<5) & (rgb.mean(2)>40) & (rgb.mean(2)<134)
             & (z>table+.018)&(z<cabinet["top"]-.006))
    cloud = world[metal]
    if len(cloud)<24:
        return None
    # Rails are horizontal. Each dense band in height supplies a bar.
    heights = np.arange(table+.02, cabinet["top"], .002)
    if not len(heights):
        return None
    density = np.array([np.sum(abs(cloud[:,2]-h)<.006) for h in heights])
    peaks = []
    for i in np.argsort(-density):
        if density[i]<8:
            break
        if all(abs(heights[i]-h)>.025 for h in peaks):
            peaks.append(heights[i])
        if len(peaks)==3:
            break
    if len(peaks)!=3:
        return None
    bar = cloud[abs(cloud[:,2]-np.median(peaks)) < .008]
    center = np.median(bar, axis=0)
    _, axes = np.linalg.eigh(np.cov(bar[:,:2].T))
    outward = axes[:,0]
    if np.dot(outward, center[:2]-cabinet["xyz"][:2])<0:
        outward = -outward
    # Local +z points out between fingers; local y is the closing axis.
    inward = np.array([-outward[0],-outward[1],0.])
    up = np.array([0.,0.,1.])
    rot = np.column_stack((np.cross(up,inward),up,inward))
    angle = np.arccos(np.clip((np.trace(rot)-1)/2,-1,1))
    axis = np.array([rot[2,1]-rot[1,2],rot[0,2]-rot[2,0],rot[1,0]-rot[0,1]])
    if np.linalg.norm(axis) < 1e-7:
        _, vectors = np.linalg.eigh((rot+rot.T)/2)
        axis = vectors[:,-1]
    return center, outward, axis*angle/np.linalg.norm(axis)


def surface_support(obs, points, colors, rise):
    """Fraction of reference surface samples visible at a vertical displacement."""
    shifted = points + [0., 0., rise]
    best = 0.
    for view in ("agentview", "wrist"):
        T = np.asarray(obs["camera_extrinsics"][view])
        K = np.asarray(obs["camera_intrinsics"][view])
        depth = np.asarray(obs["depth"][view]).squeeze()
        rgb = np.asarray(obs["images"][view])
        cam = (shifted - T[:3, 3]) @ T[:3, :3]
        uv = np.rint(cam[:, :2] / np.maximum(cam[:, 2:3], 1e-6)
                     * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(int)
        u, v = uv.T
        valid = ((cam[:, 2] > 0) & (u >= 0) & (u < depth.shape[1])
                 & (v >= 0) & (v < depth.shape[0]))
        u, v = u[valid], v[valid]
        match = ((abs(depth[v, u] - cam[valid, 2]) < .009)
                 & (np.mean(abs(rgb[v, u] - colors[valid]), axis=1) < 48))
        best = max(best, np.count_nonzero(match) / len(points))
    return best


def run_bowl(obs, world, table, bowl, plate, move, folder):
    center = np.asarray(bowl["xyz"][:2])
    top = bowl["top"]
    x, y, z, w = obs["eef_quat"]
    closing = np.array([2*(x*y-z*w), 1-2*(x*x+z*z)], dtype=float)
    closing /= max(np.linalg.norm(closing), 1e-6)
    tangent = np.array([-closing[1], closing[0]])
    h, width = world.shape[:2]
    x0, y0, x1, y1 = np.rint(bowl["box"]).astype(int)
    box = np.s_[max(0,y0):min(h,y1), max(0,x0):min(width,x1)]
    cloud = world[box].reshape(-1,3)
    colors = np.asarray(obs["images"]["agentview"])[box].reshape(-1,3).astype(float)
    use = ((cloud[:,2] > table+.012) & (cloud[:,2] <= top+.01)
           & (np.linalg.norm(cloud[:,:2]-center, axis=1) < .075))
    cloud, colors = cloud[use], colors[use]
    rim = cloud[cloud[:,2] >= top-.008, :2]
    if len(rim) < 5:
        return
    # Use the center of the observed arc; move inward as the bowl tapers.
    along = (rim-center) @ closing
    across = (rim-center) @ tangent
    grasp = max(table+.012, top-.030)
    clear = max(plate["top"]+.11, top-.012+.15)
    release = plate["top"]+.035

    def held(out, seated_z, phase, ref, appearance):
        gap = float(abs(np.diff(out["gripper_qpos"])[0]))
        dz = float(out["eef_pos"][2]-seated_z)
        resting = surface_support(out, ref, appearance, 0.)
        rising = max(surface_support(out, ref, appearance, dz*s) for s in (.65,.85,1.))
        ok = bool(.0028 < gap < .055 and dz > .016
                  and rising >= .15 and rising > resting+.07)
        with (folder/"bowl_feedback.jsonl").open("a") as f:
            print(json.dumps(dict(phase=phase, gap=gap, dz=dz, resting=resting,
                                  rising=rising, accept=ok)), file=f)
        return ok

    for attempt, side in enumerate((1., -1.), 1):
        prefix = f"{attempt}_"
        near_axis = abs(across) < .023
        if sum(near_axis) < 4:
            return
        edge = np.percentile(side*along[near_axis], 90)
        arc = rim[near_axis & (side*along >= edge-.008)]
        if edge < .024 or len(arc) == 0:
            return
        xy = np.median(arc, axis=0) - side*closing*.010
        # Track surfaces away from either finger, within the selected object.
        visible = (cloud[:,:2]-xy) @ (side*closing) < -.040
        ref, appearance = cloud[visible], colors[visible]
        if len(ref) < 12:
            return
        move(xy, clear, -1, prefix+"approach")
        move(xy, grasp, -1, prefix+"descend")
        seat = move(xy, grasp, 1, prefix+"grasp")
        if attempt == 1:
            seat = move(xy, grasp, 1, prefix+"squeeze")
        seated_z = seat["eef_pos"][2]
        trial = move(xy, seated_z+.040, 1, prefix+"trial")
        if not held(trial, seated_z, prefix+"trial", ref, appearance):
            if attempt == 1:
                move(xy, clear, -1, "withdraw")
            continue
        lift = move(xy, clear, 1, prefix+"lift")
        if not held(lift, seated_z, prefix+"lift", ref, appearance):
            return
        drop = np.array(plate["xyz"][:2]) + xy-center
        move(drop, clear, 1, prefix+"transport")
        move(drop, release, 1, prefix+"place_attempt")
        move(drop, release, -1, prefix+"release")
        move(drop, clear, -1, prefix+"retreat")
        return


class CapPolicy(ImperativePolicyBase):
    policy_id = "cap_rsi_round4_can"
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
        lids = []
        other = None
        if kind in ("one_can", "two_cans"):
            for view in ("wrist","agentview"):
                lids.extend(lid_candidates(obs,table,view))
            boxes = candidates["soup"] + candidates.get("sauce",[])
            other = choose_other_lid(lids,selected["soup"],boxes)
        if kind == "bowl" and all(candidates.values()):
            # A serving plate is shallow. Three separately localized objects
            # must also satisfy the instruction's between relation.
            triples = []
            for plate in candidates["plate"]:
                for ramekin in candidates["ramekin"]:
                    a,b = [np.array(obj["xyz"][:2]) for obj in (plate,ramekin)]
                    for bowl in candidates["bowl"]:
                        c = np.array(bowl["xyz"][:2])
                        if min(np.linalg.norm(a-c),np.linalg.norm(b-c),np.linalg.norm(a-b)) < .045:
                            continue
                        score = (np.linalg.norm(c-(a+b)/2) + 2*max(0,plate["top"]-table-.025)
                                 - .05*(plate["score"]+ramekin["score"]+bowl["score"]))
                        triples.append((score,plate,ramekin,bowl))
            if triples:
                _,selected["plate"],selected["ramekin"],selected["bowl"] = min(triples,key=lambda x:x[0])
        (folder/"perception.json").write_text(json.dumps(dict(
            instruction=obs["instruction"],table_z=table,candidates=candidates,
            selected=selected,lids=lids,other_lid=other),indent=2))
        write_review(folder, "detections", obs, selected)

        def move(xy,z,grip,phase,orientation=None):
            kwargs = {} if orientation is None else dict(zip(("rx","ry","rz"),orientation))
            out = api.move_to(*map(float,xy),float(z),gripper=grip,**kwargs)
            write_review(folder,phase,out)
            with (folder/"moves.jsonl").open("a") as f:
                print(json.dumps(dict(phase=phase,xyz=[*xy,z],reached=out["eef_pos"],
                                      fingers=out["gripper_qpos"],grip=grip)),file=f)
            return out

        if kind == "drawer":
            geometry = drawer_geometry(obs,world,selected["cabinet"],table)
            if geometry is None:
                return
            center,direction,orientation = geometry
            for distance,grip,phase in [(.12,-1,"approach"),(.035,-1,"align"),
                                         (0,-1,"handle"),(0,1,"grasp"),
                                         (.065,1,"pull"),(.15,1,"pull_end")]:
                move(center[:2]+distance*direction,center[2],grip,phase,orientation)
            return

        dest = selected["plate" if kind=="bowl" else "basket"]
        if not dest:
            return
        if kind in ("one_can","two_cans") and other is None and selected["soup"]:
            anchor = np.array(selected["soup"]["xyz"][:2])
            alternatives = [b for b in boxes if np.linalg.norm(anchor-b["xyz"][:2])>.065]
            if alternatives:
                proposal = max(alternatives,key=lambda b:b["score"])
                survey = move(proposal["xyz"][:2],max(proposal["top"]+.18,dest["top"]+.12),
                              -1,"inspect_other_can")
                other = choose_other_lid(lid_candidates(survey,table,"wrist"),selected["soup"],boxes)
        if kind=="bowl":
            if selected["bowl"]:
                run_bowl(obs, world, table, selected["bowl"], dest, move, folder)
            return
        if kind=="one_can":
            target = other
            source = "original_lid_match"
            if target is None:
                target = alternate_soup_lid(obs, lids, selected["soup"], candidates["soup"])
                source = "projected_lid"
            if target is None:
                target = selected["soup"]
                source = "original_language_proposal"
            (folder/"can_choice.json").write_text(json.dumps(
                {"source": source, "target": target, "language_first": selected["soup"]}, indent=2))
            targets = [target]
        else:
            targets = [selected["soup"],other]
        for i,target in enumerate(targets):
            if not target:
                return
            center = np.array(target["xyz"][:2])
            xy = center.copy()
            drop = np.array(dest["xyz"][:2])
            height = max(.025,target["top"]-table)
            grasp = table+.55*height
            if kind=="two_cans":
                drop[1] += (.022 if i==0 else -.022)
            clear = max(dest["top"]+.11,grasp+.15)
            release = (dest["top"]+.035 if kind=="bowl"
                       else max(table+.75*height,dest["top"]-.018))
            prefix = str(i+1)+"_"
            move(xy,clear,-1,prefix+"approach")
            move(xy,grasp,-1,prefix+"descend")
            move(xy,grasp,1,prefix+"grasp")
            move(xy,clear,1,prefix+"lift")
            move(drop,clear,1,prefix+"transport")
            move(drop,release,1,prefix+"place_attempt")
            move(drop,release,-1,prefix+"release")
            move(drop,clear,-1,prefix+"retreat")
