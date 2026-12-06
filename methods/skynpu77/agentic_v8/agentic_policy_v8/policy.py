"""An RGB-D agent taking image-grounded skill decisions with a local Qwen3-VL."""
import atexit
import base64
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from .bowl import rim_grasp
from .cans import CanScene
from .drawer import drawer_pose
from harness.math_kinematics import deproject_pixel_to_world
from harness.policy_protocol import BasePolicy


PROMPT = """You operate a simulated robot arm using its front camera. Complete the user instruction.
Return only JSON with keys skill, point, reference and item. Choose a skill from the supplied list.
Use [x,y] coordinates in the image normalized to 0..1000 (left to right and top to bottom).
For pick, point precisely at the center of the can lid, or at the nearest visible rim of the specified black bowl.
The alphabet soup can has a blue side label with a gold lower band. The rectangular red food carton and the red-green tomato can are other objects. For the blue can, aim at the middle of the dark oval metal top.
For deposit, point at the center of the inside bottom of the basket or center of the plate.
For drawer, point at the middle drawer handle and put a point farther inside the cabinet in reference.
For other skills use null for reference. For item use a short name, independently identifying each requested object.
If the previous grasp missed, locate the object again. Use inspect only when you cannot identify a target."""


def project(obs, point):
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError("Expected two pixel coordinates")
    uv = np.asarray(point, dtype=float)
    if not np.all(np.isfinite(uv)) or np.any(uv < 0) or np.any(uv > 1000):
        raise ValueError("Pixel outside normalized image")
    depth = np.asarray(obs["depth"]["agentview"]).squeeze()
    height, width = depth.shape
    u, v = np.rint(uv / 1000 * [width-1, height-1]).astype(int)
    patch = depth[max(0,v-1):v+2,max(0,u-1):u+2]
    good = patch[np.isfinite(patch) & (patch > 0)]
    if not good.size:
        raise ValueError("Target has no valid depth")
    return np.array(deproject_pixel_to_world(u, v, float(np.median(good)),
        obs["camera_intrinsics"]["agentview"], obs["camera_extrinsics"]["agentview"]))


def waypoint(pos, grip, orientation=None):
    pose = list(map(float, pos))
    if orientation is not None:
        pose.extend(map(float, orientation))
    return pose + [float(grip)]


class GroundedAgent(BasePolicy):
    family = "agentic"
    control_mode = "macro_target_eef"
    policy_id = "qwen3vl4b_grounded_skills_v8"

    def __init__(self):
        self.proc = subprocess.Popen(
            [os.environ["VLM_PYTHON"], "-u", str(Path(__file__).with_name("vlm.py")), os.environ["VLM_WEIGHTS"]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        atexit.register(self.close)
        response = self.proc.stdout.readline()
        if not response or not json.loads(response).get("ready"):
            raise RuntimeError("Could not initialize local vision-language model")

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.terminate()

    def reset(self, meta):
        self.bowl_pick = None
        self.plate = None
        self.history = []
        self.pending = None
        self.delivered = set()
        self.basket = None
        self.grip = -1
        self.held = None
        self.trace = Path(os.environ["AGENT_TRACE"]) / (meta["episode_id"] + ".jsonl")
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        self.trace.write_text("")

    def ask(self, obs, prompt, state):
        buf = io.BytesIO()
        Image.fromarray(obs["images"]["agentview"]).save(buf,format="PNG")
        req = {"prompt":prompt+"\n"+json.dumps(state), "png":base64.b64encode(buf.getvalue()).decode()}
        self.proc.stdin.write(json.dumps(req)+"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Vision-language model exited during rollout")
        return json.loads(line)

    def act(self, obs):
        instruction = obs["instruction"].lower()
        if "soup" in instruction and "basket" in instruction:
            requested = {"soup", "tomato"} if "tomato" in instruction else {"soup"}
            return self.move_cans(obs, requested)
        if "bowl" in instruction and "plate" in instruction:
            return self.move_bowl(obs)
        current = np.array(obs["eef_pos"])
        gap = abs(float(obs["gripper_qpos"][1])-float(obs["gripper_qpos"][0]))
        if self.history and self.history[-1]["skill"] == "pick" and gap < 0.003:
            self.held = None
            self.history[-1]["feedback"] = "fingers closed fully; grasp likely missed"
        if self.held:
            menu = ["deposit", "pick", "inspect"]
        else:
            menu = ["pick", "drawer", "inspect"]
        state = {"instruction":obs["instruction"], "skills":menu, "last_grasped":self.held,
                 "finger_gap_m":round(gap,3),"recent_actions":self.history[-5:]}
        response = self.ask(obs, PROMPT, state)
        output = response["text"]
        try:
            decision, _ = json.JSONDecoder().raw_decode(output[output.index("{"):])
            skill = decision["skill"]
            if skill not in menu:
                raise ValueError("Unavailable skill")
            item = str(decision.get("item",""))[:60]
            if skill == "inspect":
                actions = [waypoint(current, self.grip)]
            else:
                target = project(obs, decision["point"])
                if np.linalg.norm(target-current) > 0.85:
                    raise ValueError("Point exceeds reachable workspace")
                above = np.array([0.,0.,0.12])
                if skill == "pick":
                    bowl = "bowl" in (item+" "+obs["instruction"]).lower()
                    under = 0.018 if bowl else 0.045
                    pinch = target - [0.,0.,under]
                    actions = [waypoint(target+above,-1), waypoint(pinch,-1),
                               waypoint(pinch,1),waypoint(target+above,1)]
                    self.held, self.grip = item or "object", 1
                elif skill == "deposit":
                    hover = target+[0.,0.,0.17]
                    release = target+[0.,0.,0.105]
                    actions = [waypoint(hover,1),waypoint(release,1),waypoint(release,-1),waypoint(hover,-1)]
                    self.held, self.grip = None, -1
                else:
                    handle, outward, orient = drawer_pose(obs, decision["point"])
                    approach = handle + 0.12*outward
                    pinch = handle - 0.006*outward
                    actions = [waypoint(approach + [0,0,0.05],-1,orient),
                               waypoint(approach,-1,orient), waypoint(pinch,-1,orient),
                               waypoint(pinch,1,orient), waypoint(handle+0.09*outward,1,orient),
                               waypoint(handle+0.20*outward,1,orient)]
                    self.grip = 1
            event = {"skill":skill, "item":item}
        except (KeyError,ValueError,TypeError,IndexError) as exc:
            actions = [waypoint(current, self.grip)]
            event = {"skill":"inspect","feedback":str(exc)}
        self.history.append(event)
        cost = {"macro_turn_increment":1,"llm_total_calls":1,"llm_unique_calls":1,
                "prompt_tokens":response["prompt_tokens"],"completion_tokens":response["completion_tokens"]}
        with self.trace.open("a") as f:
            f.write(json.dumps({"step":obs["step"],"decision":event,"raw":output,"cost":cost,"waypoints":actions})+"\n")
        return actions, cost

    def move_cans(self, obs, requested):
        scene = CanScene(obs)
        gap = abs(float(np.diff(obs['gripper_qpos'])[0]))
        feedback = {}
        if self.pending:
            skill, name, origin = self.pending
            if skill == 'pick':
                verified, pixels = scene.carried(name, origin, gap)
                self.held = name if verified else None
                feedback = dict(pick=name, verified=verified, elevated_pixels=pixels)
            else:
                mask = scene.blue if name == 'soup' else scene.green
                inside = np.all(np.abs(scene.cloud[:,:,:2]-self.basket[:2]) < [.085,.085], axis=-1)
                visible = inside & (scene.z > scene.table+.023) & (scene.z < self.basket[2]+.065)
                count = int((mask & visible).sum())
                if count >= 8:
                    self.delivered.add(name)
                feedback = dict(released=name, basket_color_pixels=count, visible_in_basket=count>=8)
            self.pending = None
        remaining = sorted(requested - self.delivered)
        lids = {}
        if not self.held:
            for candidate in remaining:
                try:
                    lids[candidate] = scene.find_can(candidate)
                except ValueError:
                    pass
        menu = ['deposit'] if self.held else (['pick'] if lids else ['inspect'])
        prompt = ("Control the arm to complete the instruction. Return exactly one JSON object. "
                  "Choose skill from skills and item from allowed_items. When picking, choose the "
                  "order of visible targets using the image. The RGB-D detector has located the "
                  "available targets. soup is the blue/gold cylinder; tomato is the red/green cylinder. "
                  "Set basket_point to [x,y], normalized to 0..1000, pointing inside the white basket. "
                  "Example format: {\"skill\":\"pick\",\"item\":\"tomato\",\"basket_point\":[220,500]}.")
        state = dict(instruction=obs['instruction'], skills=menu, held=self.held,
                     allowed_items=[self.held] if self.held else list(lids),
                     remaining=remaining, previous_feedback=feedback)
        response = self.ask(obs, prompt, state)
        raw = response['text']
        event = dict(skill='inspect', feedback=feedback, gap=gap, eef=scene.eef.tolist(),
                     table=scene.table, held=self.held, visible_deliveries=sorted(self.delivered))
        actions = [waypoint(scene.eef, self.grip)]
        try:
            dec,_ = json.JSONDecoder().raw_decode(raw[raw.index('{'):])
            skill, name = dec['skill'],dec['item']
            if self.basket is None:
                self.basket = scene.basket(dec['basket_point'])
            event['basket'] = self.basket.tolist()
            if skill not in menu:
                raise ValueError('Skill unavailable')
            if skill == 'pick':
                if name not in lids:
                    if len(lids) != 1:
                        raise ValueError('Requested can is not visible')
                    event['requested_item'] = name
                    name = next(iter(lids))
                    event['selection_feedback'] = 'Only this outstanding can has a visible lid and label'
                lid = lids[name]
                pinch = lid-[0,0,.045]
                above = lid+[0,0,.115]
                actions = [waypoint(above,-1),waypoint(pinch,-1),waypoint(pinch,1),waypoint(above,1)]
                self.pending = ('pick',name,lid)
                self.grip = 1
                event['lid'] = lid.tolist()
            elif skill == 'deposit':
                if name != self.held:
                    raise ValueError('Requested can differs from the one held')
                side = .025 if name == 'tomato' else -.025
                hover = self.basket + [side,0,.10]
                release = self.basket + [side,0,.025]
                actions = [waypoint(hover,1),waypoint(release,1),waypoint(release,-1),waypoint(hover,-1)]
                self.pending = ('deposit',name,None)
                self.grip,self.held = -1,None
            event.update(skill=skill,item=name)
        except (KeyError,ValueError,TypeError,IndexError) as exc:
            event['error'] = str(exc)
        cost = dict(macro_turn_increment=1,llm_total_calls=1,llm_unique_calls=1,
                    prompt_tokens=response['prompt_tokens'],completion_tokens=response['completion_tokens'])
        with self.trace.open('a') as f:
            f.write(json.dumps(dict(step=obs['step'],decision=event,raw=raw,cost=cost,waypoints=actions))+'\n')
        return actions,cost

    def move_bowl(self, obs):
        current = np.asarray(obs["eef_pos"])
        gap = abs(float(np.diff(obs["gripper_qpos"])[0]))
        feedback = {}
        held = False
        if self.bowl_pick is not None:
            pinch, offset, top = self.bowl_pick
            scene = CanScene(obs)
            center = current[:2] - offset
            dist = np.linalg.norm(scene.cloud[:, :, :2] - center, axis=-1)
            # Look for an elevated part of the bowl away from the fingers.
            away = np.linalg.norm(scene.cloud[:, :, :2] - current[:2], axis=-1) > .045
            visible = (dist < .064) & away & (scene.z > top+.025) & (scene.z < current[2]+.012)
            elevated = np.count_nonzero(visible & (np.ptp(scene.rgb, axis=-1) < 32))
            held = gap > .003 and elevated >= 10
            feedback = dict(gap=gap, elevated_pixels=int(elevated), held=bool(held))
        expected = 'deposit' if held else 'pick'
        prompt = ("Study the arm's front image. Select the bowl described by the instruction, "
                  "using its relation to the plate and ramekin. Return JSON with skill, bowl, ramekin and plate. "
                  "Use the available skill. Give [x,y] in 0..1000 at the CENTER of the specified "
                  "bowl, destination plate and small light-colored ramekin. Do not give rim points.")
        response = self.ask(obs, prompt, dict(instruction=obs['instruction'], skills=[expected], feedback=feedback))
        raw = response['text']
        event = dict(skill='inspect', feedback=feedback)
        actions = [waypoint(current, self.grip)]
        try:
            dec, _ = json.JSONDecoder().raw_decode(raw[raw.index('{'):])
            if dec['skill'] != expected:
                raise ValueError('Skill disagrees with grasp feedback')
            if expected == 'pick':
                self.plate = project(obs, dec['plate'])
                ramekin = project(obs, dec['ramekin'])
                pinch, offset, top = rim_grasp(obs, dec['bowl'], self.plate, ramekin)
                self.bowl_pick = (pinch, offset, top)
                hover = pinch + [0,0,.095]
                actions = [waypoint(hover,-1),waypoint(pinch,-1),waypoint(pinch,1),waypoint(pinch,1),waypoint(hover,1)]
                self.grip = 1
                event.update(pinch=pinch.tolist(), offset=offset.tolist(), plate=self.plate.tolist())
            else:
                drop = self.plate + np.r_[offset,.056]
                hover = drop + [0,0,.072]
                actions = [waypoint(hover,1),waypoint(drop,1),waypoint(drop,-1),waypoint(hover,-1)]
                self.grip = -1
                self.bowl_pick = None
            event['skill'] = expected
        except (KeyError,ValueError,IndexError,TypeError) as exc:
            event['error'] = str(exc)
        cost = dict(macro_turn_increment=1,llm_total_calls=1,llm_unique_calls=1,
                    prompt_tokens=response['prompt_tokens'],completion_tokens=response['completion_tokens'])
        with self.trace.open('a') as f:
            f.write(json.dumps(dict(step=obs['step'],decision=event,raw=raw,cost=cost,waypoints=actions))+'\n')
        return actions,cost
