"""Test view choice on the real S24 label-reading sequence and on contradictory evidence."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from contracts import GripperCalibration, PandaIK, measured_pose
from inspection_geometry import observed_azimuth_step, partial_label_view, partial_text_coverage
from skills_v2 import Skills, fits_wrist_mask
from test_skills_v2 import FabricatedRobot, IKFixture


class NextCommand(Exception):
    pass


def read(path):
    return json.loads(path.read_bytes())


def camera_eye(obs,cal):
    pose=measured_pose(obs)
    return pose[:3,3]+pose[:3,:3]@np.array([.05,0,-cal.site_z_m])


def observed(folder,step):
    src=folder/"public"/f"s{step:04d}"
    obs=read(src/"robot.json")
    with np.load(src/"geometry.npz",allow_pickle=False) as geometry:
        for g in ("camera_intrinsics","camera_extrinsics","depth"):
            obs[g]={k[len(g)+1:]:geometry[k] for k in geometry.files if k.startswith(g+"_")}
    obs["remaining_steps"]=750-step
    return obs


class WordGrowth(unittest.TestCase):
    def test_letter_gain_is_used_only_for_the_next_camera_and_never_for_identity(self):
        sk=Skills(FabricatedRobot(),{},"long",None,ik=IKFixture())
        target={"id":"a1","points":np.tile([.1,.1,.1],(12,1)),"continuous":True}
        def visit(text,deg,step):
            rad=np.deg2rad(deg);eye=np.array([.1+.18*np.cos(rad),.1+.18*np.sin(rad),.20])
            reading={"visible_words":text,"reason":"insufficient_readable_evidence","product":None,
                     "model_category":"tomato sauce","observed_step":step,"observed_view":"wrist","ocr":[]}
            return sk._remember_inspection_pose(target,{"id":"w1","source_step":step},reading,eye)
        self.assertFalse(visit("TOM SA",10,1))
        self.assertFalse(visit("TOM SA",25,2))
        self.assertFalse(visit("MILK",35,3))
        self.assertTrue(visit("TOM SAU",30,4).get("tomato sauce"))
        self.assertAlmostEqual(sk.reading_poses["a1","tomato sauce"]["turn"],20.)
        self.assertFalse(visit("TOM SA",50,5))
        self.assertEqual(sk.reading_poses["a1","tomato sauce"]["step"],4)
        self.assertNotIn("a1",sk.names)
        self.assertIsNone(observed_azimuth_step([.1,0],[.1,.003]))
        self.assertIsNone(observed_azimuth_step([.1,0],[-.1,0]))


class ArchivedCameraTrial(unittest.TestCase):
    def test_real_076_proposes_a_checked_view_beyond_the_improved_reading(self):
        base=Path(os.environ.get("S25_PUBLIC_ROOT","/nonexistent"))
        assets=Path(os.environ.get("S25_DEPTH_ROOT","/nonexistent"))
        folder=base/"trials"/"7";depth_path=assets/"s24-dev076-fixed.npz";xml=assets/"s23-panda-robot.xml"
        if not all(f.exists() for f in (folder,depth_path,xml)):
            self.skipTest("Set S25_PUBLIC_ROOT and S25_DEPTH_ROOT to the recorded S24 public observations")
        commands={c["step"]:np.asarray(c["command"]) for c in read(folder/"commands.json")}
        events=[json.loads(x) for x in (folder/"measurements.jsonl").read_bytes().splitlines()]
        obs={s:observed(folder,s) for s in (56,82,100,108,139)}
        with np.load(depth_path,allow_pickle=False) as z:depth={s:z[f"s{s:04d}"] for s in obs}
        scans={(r["step"],r["view"],tuple(r["queries"])):r["result"] for f in folder.glob("visual-*.json") if (r:=read(f))}
        fixed=next(e["track_id"] for e in events if e["kind"]=="inspection_pose_hint" and e["step"]==56 and e["query"]=="tomato sauce")
        def scenario(hill):
            pending=[];trace=[];actual=[56];receipts=[]
            def analyze(o,q,view):return scans[o["step"],view,tuple(q)]
            def move(x,y,z,rx,ry,rz,gripper):
                new=np.asarray([x,y,z,rx,ry,rz,gripper])
                if actual[0]==82:
                    np.testing.assert_allclose(new,commands[82],atol=1e-6,rtol=0)
                    actual[0]=100;sk.self_depth_cache=(100,depth[100],None,None)
                    return
                pending.append(new);raise NextCommand()
            api=SimpleNamespace(get_obs=lambda:obs[actual[0]],move_to=move)
            sk=Skills(api,{"max_macro_turns":25},"long",SimpleNamespace(analyze=analyze),ik=PandaIK(xml),observer=receipts.append)
            def bind(s):actual[0]=s;sk.self_depth_cache=(s,depth[s],None,None)
            bind(56);a=next(o for o in sk._scene()["instances"] if o["id"]==fixed)
            wz=sk._scene("wrist",("alphabet soup",))
            wid=next(e["evidence"]["wrist_id"] for e in events if e["kind"]=="inspection_reading" and e["step"]==56)
            w=next(o for o in wz["instances"] if o["id"]==wid)
            self.assertIs(fits_wrist_mask(a,w,sk.obs,sk.cal),True)
            sk._remember_inspection_pose(a,w,wz["labels"]["alphabet soup"]["evidence"]["readings"][wid],camera_eye(sk.obs,sk.cal))
            bind(82);sk.turns=sum(t<82 for t in commands)
            for e in events:
                if e["step"]>82:break
                if e["kind"]=="identity" and e.get("track_id") and e.get("center_xyz") is not None:
                    tid=e["track_id"];sk.names[tid]=e["query"];sk.ids[tid]=tid;sk.expected[tid]=np.asarray(e["center_xyz"])
            exclude=[k for k,y in sk.names.items() if y=="alphabet soup"]
            self.assertEqual(len(exclude),1)
            original=sk._inspection_route
            def plan(t,direction,q,**kw):
                key,r=original(t,direction,q,**kw)
                trace.append({"step":actual[0],"target":t["id"],"heading_deg":float(np.rad2deg(np.arctan2(direction[1],direction[0]))),
                              "feasible":bool(r),"waypoints":len(r)})
                return key,r
            sk._inspection_route=plan
            with (nullcontext() if hill else patch("skills_v2.observed_azimuth_step",return_value=None)):
                with self.assertRaises(NextCommand):
                    sk.look_closer("tomato sauce",exclude=exclude)
            self.assertNotIn("tomato sauce",sk.names.values())
            return pending[0],trace,receipts
        after,trace,ev=scenario(True);original,control,_=scenario(False)
        np.testing.assert_allclose(original,commands[100],atol=1e-6,rtol=0)
        self.assertFalse(np.allclose(after,original,atol=1e-6,rtol=0))
        growth=next(e for e in ev if e["kind"]=="inspection_text_growth" and e["query"]=="tomato sauce")
        self.assertEqual((growth["prior_step"],growth["source_step"],growth["previous_letters"],growth["current_letters"]),(56,100,5,6))
        new=next(row for row in trace if row["step"]==100 and row["feasible"])
        old=next(row for row in control if row["step"]==100 and row["feasible"])
        self.assertEqual(new["target"],fixed)
        self.assertGreater(new["heading_deg"],48.95)
        self.assertLess(old["heading_deg"],40)
        dest=os.environ.get("S25_INSPECTION_RECEIPT")
        if dest:
            Path(dest).write_text(json.dumps({"real_source":"S24 dev_076, calibrated public eye and RGB-D","full_historical_command_82_reproduced":True,
                "historical_step_100_command_without_growth_reproduced":True,"true_observed_scores":[5,6],"angles_last_measured_deg":[33.11,48.95],
                "measured_advance_deg":growth["azimuth_step_deg"],"new_route":new,"old_route":old,"routes":trace,
                "new_command":after.tolist(),"no_new_image_at_proposed_pose":True,"product_confirmed":False,"resets":0,"deepseek":0},indent=2),encoding="utf8")
