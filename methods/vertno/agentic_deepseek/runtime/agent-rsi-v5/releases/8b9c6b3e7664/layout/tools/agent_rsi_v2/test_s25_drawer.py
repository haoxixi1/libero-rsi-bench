"""Replay S24's two public engineering drawer starts without re-opening a simulator."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from contracts import PandaIK, measured_pose
from process_eval import ProcessObserver
from providers import grasp_geometry as geo
from skills_v2 import Skills, opening, serial, translated
from test_skills_v2 import FabricatedRobot, GraspFixture, IKFixture, VisionFixture


HERE=Path(__file__).resolve().parent
EVIDENCE=Path(os.environ.get("S25_DRAWER_EVIDENCE",HERE.parent/"evidence"))
ROOT=Path(os.environ.get("S25_PUBLIC_EIGHT",HERE.parents[4]/"course_cache/agent-rsi/plan-a-20261202/s24-eight-public/episodes/trials"))
RENDERS={"dev_051":("3","s24-dev051-fixed.npz","6361d92e4f7204a002b68b961d1ade14639b9f0bbaf0659f1dad67c529270346"),
         "dev_053":("4","s24-dev053-fixed.npz","cef7a85e3d3a672b3f451b6f8406757c9ef7b5be9a9d634d921badedd012cdad")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class PublicDrawer:
    def __init__(self,eid):
        trial,render,expected=RENDERS[eid]
        self.folder=ROOT/trial
        if not self.folder.is_dir() or not (EVIDENCE/render).is_file():
            raise unittest.SkipTest("Set S25_DRAWER_EVIDENCE and S25_PUBLIC_EIGHT to the archived public inputs")
        assert digest(EVIDENCE/render)==expected
        with np.load(EVIDENCE/render,allow_pickle=False) as z:self.robot={int(k[1:]):z[k] for k in z.files}
        self.obs={}
        for step in self.robot:
            here=self.folder/"public"/f"s{step:04d}"
            state=json.loads((here/"robot.json").read_bytes())
            with np.load(here/"geometry.npz",allow_pickle=False) as z:
                for name in ("depth","camera_intrinsics","camera_extrinsics"):
                    state[name]={v:z[f"{name}_{v}"] for v in ("agentview","wrist") if f"{name}_{v}" in z}
            self.obs[step]=state
        self.scene={}
        for f in sorted(self.folder.glob("visual-*.json")):
            row=json.loads(f.read_bytes())
            self.scene[row["step"],row["view"]]=row["result"]
        first=self.scene[0,"agentview"]["instances"]
        hs=geo.drawer_reference_patches([x for x in first if geo.matches(x,"drawer handle")],self.obs[0],self.robot[0])
        cs=geo.drawer_reference_patches([x for x in first if geo.matches(x,"cabinet")],self.obs[0],self.robot[0])
        self.model=next(m for cab in cs if (m:=geo.drawer_geometry(hs,cab)) is not None)
        self.orig=[next(h for h in hs if h["id"]==k) for k in (self.model.anchors[0],self.model.handle["id"],self.model.anchors[1])]
        self.ik=PandaIK(EVIDENCE/"s23-panda-robot.xml")
        self.commands=json.loads((self.folder/"commands.json").read_bytes())
        self.native=json.loads((self.folder/"result.json").read_bytes())["official"]
        assert self.native["episode_id"]==eid and self.native["split"]=="dev"

    def register(self,step,*,items=None,robot=None,depth_middle=False):
        items=self.scene[step,"agentview"]["instances"] if items is None else items
        obs=self.obs[step];robot=self.robot[step] if robot is None else robot
        cabinets=[x for x in items if geo.matches(x,"cabinet")]
        handles=[x for x in items if geo.matches(x,"drawer handle")]
        info={};cab=geo.registered_cabinet(cabinets,self.model,obs,robot,info)
        if cab is None:return None,info
        result=geo.registered_drawer(handles,cab,self.orig,self.model,obs,robot,allow_lower_occlusion=depth_middle,
                                     depth_middle=depth_middle,diagnostics=info)
        return result,info

    def segments_from_measured_pose(self,step):
        row,_=self.register(step,depth_middle=True)
        model=self.model;target=row[0][1]
        obs=self.obs[step];axis=model.outward
        original_mid=geo.center(self.orig[1])
        ext=float((target["registered_center"]-model.reference)@axis)
        api=type("Snapshot",(),{"get_obs":lambda _:obs})()
        sk=Skills(api,{},"goal",object(),ik=self.ik)
        sk.self_depth_cache=(step,self.robot[step],None,None)
        out={}
        for desired in (.142,.180):
            goal=translated(measured_pose(obs),(desired-ext)*axis)
            ik,clear=sk._ok_path(goal,sk._motion_cloud([target]))
            out[f"{desired:.3f}"]={"endpoint_ik":bool(ik),"swept_hand_clear_in_recorded_scene":bool(clear)}
        return {"step":step,"absolute_extension_m":ext,
                "relative_motion_m":float((target["registered_center"]-original_mid)@axis),"static_projection":out}

    def replay_to_first_new_action(self,short):
        archive=self; events=[]
        class Boundary(Exception):pass
        class API:
            def __init__(self):self.step=0;self.index=0;self.followup=None
            def get_obs(self):return archive.obs[self.step]
            def sent(self,command):
                if self.index==len(archive.commands):
                    self.followup={"step":self.step,"command":command};raise Boundary()
                item=archive.commands[self.index]
                np.testing.assert_allclose(command,item["command"],atol=2e-6,rtol=0)
                assert item["step"]==self.step
                self.index+=1;self.step=item["end_step"]
            def move_to(self,x,y,z,rx,ry,rz,gripper):self.sent([x,y,z,rx,ry,rz,gripper])
            def close_gripper(self):self.sent([*self.get_obs()["eef_pos"],1.])
            def open_gripper(self):self.sent([*self.get_obs()["eef_pos"],-1.])
        class Vision:
            def analyze(self,obs,queries,view):return archive.scene[obs["step"],view]
        class Depth:
            def render(self,obs):return archive.robot[obs["step"]]
        api=API();sk=Skills(api,{"max_macro_turns":15},"goal",Vision(),observer=events.append,ik=self.ik)
        with patch("skills_v2.public_panda_surface",return_value=Depth()):
            try:
                sk.open_drawer(**({"travel_m":.120,"pull_steps":4} if short else {"travel_m":.180,"pull_steps":5}))
            except Boundary:pass
        return {"recorded_commands_matched":api.index,"first_new_action":api.followup,
                "settled_emitted":any(e["kind"]=="drawer_settled" for e in events),
                "contact_alternative":next((e for e in events if e.get("operation")=="alternative_contact"),None),
                "last_diagnostic":next((e for e in reversed(events) if e["kind"] in ("drawer_observation","motion_check")),None)}


class PublicDrawerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=PublicDrawer("dev_051");cls.b=PublicDrawer("dev_053")

    def test_053_current_cabinet_requires_visible_unique_depth_in_the_candidate_mask(self):
        d=self.b
        result,info=d.register(74)
        self.assertIsNotNone(result,info)
        self.assertEqual(info["observed_cabinet_id"],"a4")
        self.assertGreaterEqual(info["top_same_ray_pixels_by_id"]["a4"],18)
        items=d.scene[74,"agentview"]["instances"]
        cab=next(v for v in items if v["id"]=="a4")
        sparse=geo._visible_drawer_points(geo.points(cab),d.obs[74],d.robot[74])
        distance,index=cKDTree(sparse).query(d.model.static_top)
        self.assertEqual(len(set(index[distance<.005])),16)
        self.assertIsNone(d.register(74,items=[*items,dict(cab,id="other-cabinet")])[0])
        blank=np.zeros_like(geo.mask(cab))
        self.assertIsNone(d.register(74,items=[dict(v,mask=blank) if v is cab else v for v in items])[0])
        self.assertIsNone(d.register(74,robot=d.obs[74]["depth"]["agentview"].squeeze().copy())[0])

    def test_053_contact_can_request_a_visible_supported_alternative_without_evidence_of_closure(self):
        row=self.b.replay_to_first_new_action(False)
        self.assertEqual(row["recorded_commands_matched"],2)
        self.assertIsNotNone(row["first_new_action"],row["last_diagnostic"])
        self.assertEqual(row["first_new_action"]["step"],74)
        old=np.asarray(self.b.commands[-1]["command"]);new=np.asarray(row["first_new_action"]["command"])
        np.testing.assert_allclose(new[3:],old[3:],atol=2e-6)
        delta=new[:3]-old[:3]
        span=float(delta@self.b.model.bar)
        self.assertGreater(abs(span),.014);self.assertLess(abs(span),.026)
        self.assertLess(np.linalg.norm(delta-span*self.b.model.bar),.002)
        self.assertFalse(row["settled_emitted"])

    def test_051_short_request_replays_eight_commands_then_holds_open_at_exact_pose(self):
        row=self.a.replay_to_first_new_action(True)
        self.assertEqual(row["recorded_commands_matched"],8)
        self.assertIsNotNone(row["first_new_action"],row["last_diagnostic"])
        follow=row["first_new_action"];obs=self.a.obs[102]
        self.assertEqual(follow["step"],102)
        np.testing.assert_allclose(follow["command"][:3],obs["eef_pos"],atol=1e-8)
        np.testing.assert_allclose(Rotation.from_rotvec(follow["command"][3:6]).as_matrix(),measured_pose(obs)[:3,:3],atol=1e-7)
        self.assertEqual(follow["command"][-1],-1.)
        self.assertFalse(row["settled_emitted"])
        self.assertLess(opening(obs),.066)
        self.assertGreater(opening(self.a.obs[450]),.066)
        self.assertLess(np.linalg.norm(measured_pose(self.a.obs[450])[:3,3]-measured_pose(obs)[:3,3]),.004)

    def test_051_180mm_target_is_reachable_from_the_last_real_closed_pose(self):
        row=self.a.segments_from_measured_pose(94)
        self.assertAlmostEqual(row["relative_motion_m"],.10813,places=5)
        for check in row["static_projection"].values():
            self.assertTrue(check["endpoint_ik"])
            self.assertTrue(check["swept_hand_clear_in_recorded_scene"])

    def test_closed_or_still_opening_observations_do_not_certify_disengagement(self):
        for step in (94,102):
            obs=self.a.obs[step]
            api=type("Snapshot",(),{"get_obs":lambda _:obs})()
            events=[];sk=Skills(api,{},"goal",object(),observer=events.append,ik=self.a.ik)
            target=self.a.register(step,depth_middle=True)[0][0][1]
            self.assertFalse(sk._drawer_fingers_clear(self.a.model,target))
            self.assertLess(events[-1]["opening_m"],.066)
            self.assertGreater(min(events[-1]["pad_band_points"]),0)

    def test_a_single_point_on_the_bar_cannot_be_used_for_an_alternative_grip(self):
        archive=self.b;obs=archive.obs[74];target=archive.register(74)[0][0][1]
        api=type("Snapshot",(),{"get_obs":lambda _:obs})()
        sk=Skills(api,{},"goal",object(),ik=archive.ik);sk.self_depth_cache=(74,archive.robot[74],None,None)
        command=archive.commands[-1]["command"]
        pose=np.eye(4);pose[:3,3]=command[:3];pose[:3,:3]=Rotation.from_rotvec(command[3:6]).as_matrix()
        self.assertIsNone(sk._alternative_drawer_contact(archive.model,pose,dict(target,points=geo.points(target)[:1])))


class ReleaseTimingTests(unittest.TestCase):
    def test_new_default_and_explicit_short_travels_preserve_their_targets(self):
        for requested,expected in ((None,.180),(.120,.120),(.090,.090),(.200,.200)):
            with self.subTest(requested=requested):
                robot=FabricatedRobot(drawer=True);events=[]
                sk=Skills(robot,{},"goal",VisionFixture(robot),GraspFixture(),events.append,IKFixture())
                self.assertTrue(sk.open_drawer(**({"travel_m":requested} if requested is not None else {})))
                settled=next(e for e in events if e["kind"]=="drawer_settled")
                extent=np.asarray(settled["relative_xyz"])@np.asarray(settled["outward_unit"])
                self.assertAlmostEqual(extent[-1],expected,places=3)
                self.assertLessEqual(float(np.diff(extent).max()),.050)
        for args in ({"travel_m":.201},{"travel_m":.180,"pull_steps":3}):
            robot=FabricatedRobot(drawer=True)
            sk=Skills(robot,{},"goal",VisionFixture(robot),GraspFixture(),ik=IKFixture())
            self.assertFalse(sk.open_drawer(**args))
            self.assertEqual(robot.history,[])

    def test_slow_release_holds_in_place_until_measured_and_checks_retreat(self):
        class Lag(FabricatedRobot):
            def __init__(self,mode):
                super().__init__(drawer=True);self.mode=mode;self.waits=0;self.released=None
            def open_gripper(self):
                out=super().open_gripper();self.jaw=.0585;self.released=self.xyz.copy()
                return out
            def move_to(self,x,y,z,rx,ry,rz,gripper):
                if self.released is not None and self.jaw<.066:
                    np.testing.assert_allclose([x,y,z],self.xyz,atol=1e-8)
                    assert gripper==-1
                    self.waits+=1
                    if self.mode!="stall":self.jaw=.076
                previous=self.xyz.copy()
                out=super().move_to(x,y,z,rx,ry,rz,gripper)
                if self.released is not None:
                    if self.mode=="drift":self.xyz[1]+=.02
                    if self.mode=="moved" and np.linalg.norm(self.xyz-previous)>.02:self.handles[1]["points"][:,1]+=.025
                return out
        for mode in ("normal","stall","drift","moved"):
            with self.subTest(mode=mode):
                robot=Lag(mode);events=[]
                sk=Skills(robot,{},"goal",VisionFixture(robot),GraspFixture(),events.append,IKFixture())
                self.assertEqual(sk.open_drawer(),mode=="normal")
                self.assertEqual(robot.waits,1)
                self.assertEqual(sum(k=="open" for k,_ in robot.history),1)
                watch=ProcessObserver("goal")
                for e in events:watch(e)
                self.assertEqual(watch.result()["prefix_by_target"]["middle drawer handle"],5 if mode=="normal" else 4)


def receipt():
    a,b=PublicDrawer("dev_051"),PublicDrawer("dev_053")
    _,info=b.register(74)
    out={"schema":"air5023-s25-public-drawer-replay-v1","scope":"Offline public S24 observations only; no new task reset or provider call.",
         "sources":{},"dev_053_registration":info,"dev_053_correction":b.replay_to_first_new_action(False),
         "dev_051_explicit_short_replay":a.replay_to_first_new_action(True),
         "dev_051_static_projection_from_s0094":a.segments_from_measured_pose(94),
         "dev_051_jaw":[{"step":s,"opening_m":opening(a.obs[s]),"eef_xyz":a.obs[s]["eef_pos"]} for s in (94,102,450)],
         "official_recorded":{p.native["episode_id"]:{k:p.native[k] for k in ("macro_turns","steps_taken","success_1_0x","success_1_5x")} for p in (a,b)},
         "implementation_sha256":{f:digest(HERE/f) for f in ("task_goal.py","skills_v2.py","providers/grasp_geometry.py","test_s25_drawer.py")},
         "reference_sha256":{f:{v:digest((HERE if v=="s25" else HERE.parents[1]/"s24/stage")/f) for v in ("s24","s25")}
                             for f in ("task_goal.py","task_spatial.py","task_object.py","task_long.py")},
         "design_sources":{"public_open_definition":"../../s24/evidence/mechanism-audit.json",
                           "segmented_example":"https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/examples/libero/open_middle_drawer.py"},
         "limits":["No recorded action follows the new correction or in-place wait. No withdrawal, 180 mm displacement or new native success is recorded.",
                   "The 142 mm and 180 mm checks solve kinematics and static swept geometry from the same measured closed-pose snapshot; they do not predict drawer contact dynamics."]}
    for eid,(_,render,sha) in RENDERS.items():
        data=a if eid=="dev_051" else b
        out["sources"][eid]={"fixed_robot_depth_sha256":sha,"recorded_commands_sha256":digest(data.folder/"commands.json"),
                             "recorded_native_result_sha256":digest(data.folder/"result.json"),
                             "fixed_rgbd_geometry_sha256":{str(s):digest(data.folder/"public"/f"s{s:04d}"/"geometry.npz") for s in data.obs}}
    return serial(out)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--receipt":
        Path(sys.argv[2]).write_text(json.dumps(receipt(),allow_nan=False,indent=2)+"\n",encoding="utf-8")
    else:
        unittest.main()
