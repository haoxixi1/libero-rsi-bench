"""Replay the public S2.3 drawer RGB-D observations. No task simulator, model calls or resets."""
import copy
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from contracts import PandaIK, GripperCalibration, measured_pose
from providers import grasp_geometry as g
from skills_v2 import Skills


class EndOfRecordedPull(Exception):
    """The archive ends before any opening action."""


class ArchivedDrawer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here=Path(__file__).resolve().parent
        evidence=Path(os.environ.get("S24_DRAWER_EVIDENCE",here.parent/"evidence"))
        course=here.parents[4] if len(here.parents)>4 else here
        trial=Path(os.environ.get("S24_DRAWER_TRIAL",course/"course_cache/agent-rsi/plan-a-20261202/s23-reference/remaining-two/trials/1"))
        depth=evidence/"s23-drawer-public-robot-depth.npz";xml=evidence/"s23-panda-robot.xml"
        if not trial.is_dir() or not depth.is_file() or not xml.is_file():
            raise unittest.SkipTest("Set S24_DRAWER_EVIDENCE and S24_DRAWER_TRIAL to the public replay fixtures")
        assert hashlib.sha256(depth.read_bytes()).hexdigest()=="8257b940bc4df50742323f1419c4ccf4abcbe6cf7ab8f434b7b26bd17b04c01d"
        assert hashlib.sha256(xml.read_bytes()).hexdigest()=="263c0f9abacbc8686027ec5545bee144481cbcf5cc74aa421cbe3227030cd95e"
        cls.ik=PandaIK(xml)
        cls.records=json.loads((trial/"commands.json").read_bytes())
        cls.stamps=[cmd["step"] for cmd in cls.records]+[94]
        cls.observations={}
        with np.load(depth,allow_pickle=False) as z:
            cls.renders={int(k[1:]):z[k] for k in z.files}
        for step in cls.stamps:
            loc=trial/"public"/f"s{step:04d}"
            obs=json.loads((loc/"robot.json").read_bytes())
            with np.load(loc/"geometry.npz",allow_pickle=False) as z:
                for name in ("depth","camera_intrinsics","camera_extrinsics"):
                    obs[name]={view:z[f"{name}_{view}"] for view in ("agentview","wrist") if f"{name}_{view}" in z}
            cls.observations[step]=obs
        rows=[json.loads(f.read_bytes()) for f in trial.glob("visual-*.json")]
        cls.scenes={r["step"]:r["result"] for r in rows if r["view"]=="agentview"}
        first=cls.scenes[0]["instances"]
        by={obj["id"]:obj for obj in first if g.matches(obj,"drawer handle")}
        cabinet=next(obj for obj in first if g.matches(obj,"cabinet"))
        cls.model=g.drawer_geometry(list(by.values()),cabinet)
        cls.original=[by[cls.model.anchors[0]],cls.model.handle,by[cls.model.anchors[1]]]

    def register(self,step=94,items=None,obs=None,robot=None):
        obs=self.observations[step] if obs is None else obs
        robot=self.renders[step] if robot is None else robot
        items=self.scenes[step]["instances"] if items is None else items
        info={}
        cabinet=g.registered_cabinet([v for v in items if g.matches(v,"cabinet")],self.model,obs,robot,info)
        if cabinet is None:return None,info
        result=g.registered_drawer([v for v in items if g.matches(v,"drawer handle")],cabinet,self.original,self.model,
                                   obs,robot,allow_lower_occlusion=True,depth_middle=True,diagnostics=info)
        return result,info

    def sweep_pixels(self,obs):
        depth=obs["depth"]["agentview"].squeeze()
        valid=np.isfinite(depth)&(depth>.02)&(depth<3.)
        xyz=g.rgbd_cloud(obs,stride=1)
        offset=xyz-g.center(self.model.handle)
        in_tube=((abs(offset[:,2])<.023)&(abs(offset@self.model.bar)<.080)&
                 (offset@self.model.outward>-.025)&(offset@self.model.outward<.172))
        mask=np.zeros(depth.shape,bool);mask[valid]=in_tube
        return mask,xyz[in_tube]

    def test_saved_85_94_translation_and_cabinet_identity(self):
        for step,expected,ident,matched in ((85,.07821,"a4",42),(94,.10813,"a23",32)):
            with self.subTest(step=step):
                result,e=self.register(step)
                self.assertIsNotNone(result,e)
                self.assertEqual(e["top_reference_points"],47)
                self.assertAlmostEqual(e["top_match_by_id"][ident],matched/47)
                self.assertEqual(e["top_match_by_id"]["a20"],0.)
                self.assertEqual(e["observed_cabinet_id"],ident)
                self.assertAlmostEqual(e["middle_translation_m"],expected,places=5)
                self.assertGreater(e["middle_template_coverage"],.75)
                self.assertEqual(result[0][1]["source_step"],step)
                self.assertIsNone(result[0][0])
                self.assertEqual(result[0][1]["lower_occlusion"]["step"],step)

    def test_wrong_and_ambiguous_cabinets(self):
        items=self.scenes[94]["instances"]
        lost=[o for o in items if o["id"]!="a23"]
        self.assertIsNone(self.register(items=lost)[0])
        rival=dict(next(o for o in items if o["id"]=="a23"),id="competing-cabinet")
        self.assertIsNone(self.register(items=[*items,rival])[0])

    def test_stationary_upper_and_observed_lower_occlusion_are_required(self):
        items=self.scenes[94]["instances"]
        other=[dict(o,id="wrong-upper") if o["id"]=="a3" else o for o in items]
        self.assertIsNone(self.register(items=other)[0])
        moved=[dict(o,points=g.points(o)+.030*self.model.outward) if o["id"]=="a3" else o for o in items]
        self.assertIsNone(self.register(items=moved)[0])
        obs=copy.deepcopy(self.observations[94])
        static=g.points(self.original[0])
        cam=np.asarray(obs["camera_extrinsics"]["agentview"]);k=np.asarray(obs["camera_intrinsics"]["agentview"])
        pc=(static-cam[:3,3])@cam[:3,:3];uv=np.rint(pc[:,:2]/pc[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
        # A missing mask alone is insufficient when raw rays show the lower handle at rest.
        obs["depth"]["agentview"].squeeze()[uv[:,1],uv[:,0]]=pc[:,2]
        self.assertIsNone(self.register(obs=obs)[0])

    def test_hand_occlusion_and_flat_drawer_front_are_not_handle_witnesses(self):
        rest=self.observations[0];hand=self.renders[0].copy();rest_mask=g.mask(self.model.handle)
        hand[rest_mask]=rest["depth"]["agentview"].squeeze()[rest_mask]
        cleaned=g.drawer_reference_patches([self.model.handle],rest,hand)[0]
        self.assertEqual(len(g.points(cleaned)),0)
        obs=copy.deepcopy(self.observations[94]);mask,tube=self.sweep_pixels(obs)
        depth=obs["depth"]["agentview"].squeeze()
        robot=self.renders[94].copy();robot[mask]=depth[mask]
        self.assertIsNone(self.register(obs=obs,robot=robot)[0])
        # Retain a current thin flat slice in the swept strip instead of a 3-D handle.
        accepted=self.register()[0][0][1]["registered_center"]
        keep=abs((tube-accepted)@self.model.outward)<.0012
        self.assertGreater(int(keep.sum()),0)
        yy,xx=np.where(mask);depth[yy[~keep],xx[~keep]]=np.nan
        self.assertIsNone(self.register(obs=obs)[0])

    def test_hand_motion_does_not_substitute_for_depth(self):
        obs=copy.deepcopy(self.observations[0])
        obs["eef_pos"]=(np.array(obs["eef_pos"])+.12*self.model.outward).tolist()
        out,info=self.register(0,obs=obs,robot=self.renders[0])
        self.assertIsNotNone(out,info)
        self.assertLess(abs(info["middle_translation_m"]),.001)

    def test_competing_real_handle_depth_surfaces_are_ambiguous(self):
        earlier=self.register(85)[0][0][1]
        obs=copy.deepcopy(self.observations[94]);m=g.mask(earlier)
        # Reinsert a second measured handle surface 30 mm behind the live one.
        # Both high-scoring translations must stay on the table until uniqueness is checked.
        obs["depth"]["agentview"].squeeze()[m]=self.observations[85]["depth"]["agentview"].squeeze()[m]
        outcome,info=self.register(obs=obs)
        self.assertIsNone(outcome)
        self.assertIn("two distinct translations",info["reason"])

    def test_finger_gap_requires_real_target_surface_and_rejects_foreign_surface(self):
        obs=copy.deepcopy(self.observations[94]);robot=self.renders[94]
        target=self.register()[0][0][1];pose=measured_pose(obs)
        pad=GripperCalibration().pad_center(pose,obs["gripper_qpos"])
        def check():
            return g.drawer_pad_witness(obs,robot,pose,pad,self.model.handle,target)
        valid,proof=check()
        self.assertTrue(valid,proof)
        self.assertEqual((proof["observed_gap_pixels"],proof["observed_pad_neighbourhood_pixels"],
                          proof["unexplained_pad_pixels"]),(3,11,0))
        # Insert one conflicting first surface on an existing camera ray near the jaws.
        k=np.asarray(obs["camera_intrinsics"]["agentview"]);cam=np.asarray(obs["camera_extrinsics"]["agentview"])
        d=obs["depth"]["agentview"].squeeze();xy=(pad-cam[:3,3])@cam[:3,:3]
        u,v=np.rint(xy[:2]/xy[2]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
        conflicting=None
        from scipy.spatial import cKDTree
        tree=cKDTree(g.points(self.model.handle)+target["registered_center"]-g.center(self.model.handle))
        for y in range(v-6,v+7):
            for x in range(u-6,u+7):
                for z in np.arange(xy[2]-.025,xy[2]+.025,.002):
                    p=np.array([(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],1])*z@cam[:3,:3].T+cam[:3,3]
                    if ((abs((p-pad)@pose[:3,:3])<np.array([.011,.010,.011])).all()
                            and z<d[y,x]-.002 and abs(z-robot[y,x])>.001 and tree.query(p)[0]>.007):
                        conflicting=(y,x,z);break
                if conflicting:break
            if conflicting:break
        self.assertIsNotNone(conflicting)
        y,x,z=conflicting;d[y,x]=z
        valid,proof=check()
        self.assertFalse(valid,proof);self.assertGreater(proof["unexplained_pad_pixels"],0)

    def replay_to_open(self, missing_post=False):
        test=self
        class Replay:
            def __init__(self):self.index=0;self.open_calls=0
            def get_obs(self):
                if self.open_calls and missing_post:
                    # Fault fixture only: a next public jaw reading, without a handle observation.
                    return dict(test.observations[94],step=95,gripper_qpos=[.04,-.04],gripper_opening=.08)
                return test.observations[test.stamps[self.index]]
            def advance(self,action):
                recorded=test.records[self.index]
                test.assertEqual(self.get_obs()["step"],recorded["step"])
                np.testing.assert_allclose(action,recorded["command"],atol=1e-6)
                self.index+=1
            def move_to(self,x,y,z,rx,ry,rz,gripper):self.advance([x,y,z,rx,ry,rz,gripper])
            def close_gripper(self):
                record=test.records[self.index]
                test.assertEqual(record["command"][-1],1)
                self.advance(record["command"])
            def open_gripper(self):
                test.assertEqual(self.get_obs()["step"],94)
                self.open_calls+=1
                if not missing_post:raise EndOfRecordedPull()
        class Vision:
            def analyze(self,obs,queries,view):
                test.assertEqual(view,"agentview")
                if missing_post and obs["step"]==95:
                    return {"view":"agentview","step":95,"instances":[],"labels":{}}
                return test.scenes[obs["step"]]
        class Depth:
            def render(self,obs):
                if obs["step"]==95:
                    return np.full_like(test.renders[94],np.nan)
                return test.renders[obs["step"]]
        api=Replay();events=[]
        skills=Skills(api,{"max_macro_turns":15},"goal",Vision(),observer=events.append,ik=self.ik)
        with patch("skills_v2.public_panda_surface",return_value=Depth()):
            if missing_post:self.assertFalse(skills.open_drawer(travel_m=.120, pull_steps=4))
            else:
                with self.assertRaises(EndOfRecordedPull):skills.open_drawer(travel_m=.120, pull_steps=4)
        self.assertEqual(api.index,7)
        self.assertEqual(api.open_calls,1)
        return events

    def test_seven_archived_commands_reach_a_new_open_request_only(self):
        events=self.replay_to_open()
        witness=[e for e in events if e.get("operation")=="before_open"]
        self.assertEqual([(e["step"],e["verified"]) for e in witness],[(94,True)])
        self.assertFalse(any(e["kind"]=="drawer_settled" for e in events))

    def test_open_command_cannot_supply_a_missing_post_release_observation(self):
        events=self.replay_to_open(missing_post=True)
        self.assertTrue(any(e["step"]==95 and "post-release" in e.get("reason","") for e in events))
        self.assertFalse(any(e["kind"]=="drawer_settled" for e in events))

    def test_stale_scene_has_no_registration(self):
        class API:
            def get_obs(s):return self.observations[94]
        events=[]
        sk=Skills(API(),{},"goal",object(),observer=events.append,ik=self.ik)
        sk.drawer_template=(self.original,self.model,"a4")
        self.assertIsNone(sk._registered_drawer(self.scenes[85],allow_lower_occlusion=True))
        self.assertFalse(events[-1]["verified"])


if __name__=="__main__":
    unittest.main()
