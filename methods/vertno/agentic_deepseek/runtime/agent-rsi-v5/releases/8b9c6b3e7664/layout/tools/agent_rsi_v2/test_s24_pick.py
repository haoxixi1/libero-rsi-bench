"""Offline S2.4 pick regressions. No simulator, model service, or course reset."""
import io
import hashlib
import json
import os
import sys
import tarfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

STAGE=Path(__file__).resolve().parent
COURSE=next(p for p in STAGE.parents if (p/"course_resource").is_dir())
sys.path.insert(0,str(COURSE/"course_resource"/"Group Project"/"libero-rsi-bench"))
from test_skills_v2 import FabricatedRobot,GraspFixture,IKFixture,VisionFixture,IdealFingerCamera
from contracts import PandaIK
from skills_v2 import Skills,carry_reference,position,measured_pose,POS_TOL,translated
from providers import grasp_geometry as geometry


def archived_lift():
    archive=Path(os.environ.get("S24_PICK_ARCHIVE",STAGE.parents[1]/"evidence"/"20261202-s22-four.tar.gz"))
    if not archive.exists():
        raise unittest.SkipTest("Optional four-start engineering archive is unavailable")
    obs={52:{},59:{}}
    scenes={}
    with tarfile.open(archive,"r|gz") as tar:
        for member in tar:
            name=member.name
            if not name.startswith("episodes/trials/1/"):continue
            if "/visual-" in name:
                row=json.load(tar.extractfile(member))
                if row["step"] in obs and row["view"]=="agentview":scenes[row["step"]]=row["result"]
            elif "/public/s005" in name:
                step=int(name.split("/")[-2][1:])
                if step not in obs:continue
                if name.endswith("robot.json"):obs[step].update(json.load(tar.extractfile(member)))
                if name.endswith("geometry.npz"):
                    with np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False) as pack:
                        for group in ("depth","camera_intrinsics","camera_extrinsics"):
                            obs[step][group]={"agentview":pack[group+"_agentview"]}
            if len(scenes)==2 and all("eef_pos" in o and "depth" in o for o in obs.values()):break
    return obs,scenes


def fixture(robot=None):
    r=robot or FabricatedRobot()
    events=[];gen=GraspFixture()
    sk=Skills(r,{},"object",VisionFixture(r),gen,events.append,IKFixture())
    tid=sk.locate("alphabet soup")
    return r,sk,tid,gen,events


class PickContract(unittest.TestCase):
    def test_options_share_the_exact_pose_and_obstacles_with_execution(self):
        r,sk,tid,gen,events=fixture()
        obs_checks=[]
        normal=sk._ok_path
        def capture(goal,cloud,*args,**kw):
            if kw.get("pre_target") is not None:
                obs_checks.append((r.step,goal.copy(),cloud.copy(),kw["pre_target"].copy()))
            return normal(goal,cloud,*args,**kw)
        sk._ok_path=capture
        options=sk.grasp_options(tid,"can")
        self.assertEqual([v["rank"] for v in options],[0,1,2])
        self.assertEqual(len(r.history),0)
        self.assertEqual(sk.grasp_options(tid,"can"),options)
        options[0]["pre_xyz"][0]+=10
        self.assertNotEqual(options[0],sk.grasp_options(tid,"can")[0])
        self.assertFalse(sk.pick(tid,"can",grasp_rank=3))
        self.assertFalse(sk.pick(tid,"can",grasp_rank=True))
        self.assertEqual(r.history,[])
        checked=sk.grasp_options(tid,"can",.058)
        self.assertEqual(len(checked),3)
        self.assertEqual(gen.calls,1)
        before=len(obs_checks)
        with patch("panda_self_depth.public_panda_surface",return_value=IdealFingerCamera()):
            self.assertTrue(sk.pick(tid,"can",grasp_rank=1))
        selected=[e for e in events if e["kind"]=="grasp_plan" and e["status"]=="selected"][-1]["chosen"]
        self.assertEqual(selected,options[1])
        self.assertEqual(gen.calls,1)
        planned=next(x for x in obs_checks[:before] if np.allclose(x[1][:3,3],selected["pre_xyz"]) and
                     np.allclose(Rotation.from_matrix(x[1][:3,:3]).as_quat(),selected["pre_quat_xyzw"]))
        actual=obs_checks[before]
        for a,b in zip(planned,actual):np.testing.assert_allclose(a,b)
        self.assertTrue(sk.holding(tid))
        self.assertTrue(all(e["ik_checked"] and e["path_clear"] for e in events
                            if e["kind"]=="motion_check" and e["status"]=="arrived"))

    def test_blocked_target_is_kept_in_pregrasp_and_only_distal_pads_can_touch(self):
        r,sk,tid,_,_=fixture()
        pre=measured_pose(r.get_obs());pre[2,3]-=.04
        inside=sk.cal.pad_center(pre)+pre[:3,:3]@np.array([0.,0.,-.070])
        far=np.array([[3.,3.,3.]])
        self.assertTrue(sk._ok_path(pre,far)[1])
        self.assertFalse(sk._ok_path(pre,far,pre_target=np.array([inside]))[1])
        goal=measured_pose(r.get_obs());start=translated(goal,-.004*goal[:3,2])
        def surface(loc):return np.array([sk.cal.pad_center(goal)+goal[:3,:3]@loc])
        self.assertTrue(sk._ok_path(goal,far,start=start,contact=surface([0.,.0395,0.]))[1])
        for point in ([0.,.046,0.],[0.,.041,-.030],[0.,.0,-.070]):
            self.assertFalse(sk._ok_path(goal,far,start=start,contact=surface(point))[1])
        self.assertFalse(sk._ok_path(goal,far,start=start,contact=np.empty((0,3)))[1])

    def test_stale_or_unavailable_rank_cannot_be_substituted(self):
        r,sk,tid,gen,events=fixture()
        ok=sk.grasp_options(tid,"can");self.assertEqual(len(ok),3)
        class Unreachable:
            def feasible(self,pose,obs):return False
        r.step+=1;sk.ik=Unreachable()
        self.assertFalse(sk.pick(tid,"can",grasp_rank=1))
        self.assertEqual(gen.calls,2);self.assertEqual(r.history,[])
        miss=[e for e in events if e["kind"]=="grasp_plan" and e["phase"]=="enumerate"][-1]
        self.assertEqual(miss["status"],"rejected")
        self.assertEqual(miss["previous_source_step"],0);self.assertIsNotNone(miss["refresh_reason"])
        self.assertGreater(miss["exclusions"]["pre_ik"],0)
        self.assertIn("inverse kinematics",miss["exclusions"]["rejection_examples"][0]["reason"])

    def test_no_false_alternative_from_mirror_duplicate(self):
        _,sk,tid,_,_=fixture()
        obj=sk._track(tid);original=sk._rank_grasps(obj,"can")[0]
        goal,width,source=original
        mirror=goal.copy();mirror[:3,:3]=goal[:3,:3]@np.diag([-1.,-1.,1.])
        sk._rank_grasps=lambda *unused:[original,original,(mirror,width,source)]
        opts=sk.grasp_options(tid,"can")
        self.assertEqual(len(opts),1)
        self.assertFalse(sk.pick(tid,"can",grasp_rank=1))
        self.assertEqual(sk.turns,0)

    def test_checked_pregrasp_relay_and_macro_reserve(self):
        r,sk,tid,_,events=fixture();r.xyz[0]=-.28
        y,z=np.meshgrid(np.arange(-.065,.065,.004),np.arange(.79,.86,.003))
        wall=np.column_stack((np.full(y.size,-.19),y.ravel(),z.ravel()))
        original=sk._motion_cloud
        def visible(ignored,**kw):
            raw=original(ignored,**kw)
            if isinstance(raw,tuple):return np.vstack((raw[0],wall)),raw[1]
            return np.vstack((raw,wall))
        sk._motion_cloud=visible
        opts=sk.grasp_options(tid,"can")
        self.assertGreater(len(opts),0)
        self.assertTrue(all(p["extra_macro_cost"]==1 and len(p["pre_waypoints"])==1 for p in opts))
        goal=opts[0]
        with patch("panda_self_depth.public_panda_surface",return_value=IdealFingerCamera()):
            self.assertTrue(sk.pick(tid,"can"))
        np.testing.assert_allclose(r.history[0][1],goal["pre_waypoints"][0]["xyz"])
        np.testing.assert_allclose(r.history[1][1],goal["pre_xyz"])
        self.assertEqual(len([e for e in events if e["kind"]=="motion_check" and e["phase"]=="pregrasp" and
                              e["status"]=="arrived"]),2)
        r,sk,tid,_,_=fixture();r.xyz[0]=-.28
        original=sk._motion_cloud;sk._motion_cloud=visible;sk.max_turns=5
        self.assertEqual(sk.grasp_options(tid,"can"),[]);self.assertEqual(r.history,[])

    def test_archived_soup_with_pinned_robot_depth_and_kinematics(self):
        tr=Path(os.environ.get("S24_SOUP_TRIAL",COURSE/"course_cache/agent-rsi/plan-a-20261202/s23-reference/remaining-two/trials/2"))
        assets=Path(os.environ.get("S24_DRAWER_EVIDENCE",STAGE.parent/"evidence"))
        depth_file=assets/"s23-soup-public-robot-depth.npz";xml=assets/"s23-panda-robot.xml"
        if not all(p.exists() for p in (tr,depth_file,xml)):self.skipTest("Optional recorded public soup frame unavailable")
        for p,expected in ((depth_file,"dc56719b10b2ff20cae229ed5e284f7f4eb2efe129c2cc3ea9eea7147657b74a"),
                           (xml,"263c0f9abacbc8686027ec5545bee144481cbcf5cc74aa421cbe3227030cd95e")):
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),expected)
        records=(json.loads(p.read_bytes()) for p in sorted(tr.glob("visual-*.json")))
        scene=next(v["result"] for v in records if v["view"]=="agentview" and v["step"]==25)
        obs=json.loads((tr/"public/s0025/robot.json").read_bytes())
        with np.load(tr/"public/s0025/geometry.npz",allow_pickle=False) as pack:
            for group in ("depth","camera_intrinsics","camera_extrinsics"):
                obs[group]={"agentview":pack[group+"_agentview"]}
        with np.load(depth_file,allow_pickle=False) as pack:depth=pack["s0025"]
        class RecordedCommand(Exception):pass
        calls=[]
        def stop_after_command(*args,**kw):calls.append((args,kw));raise RecordedCommand()
        api=SimpleNamespace(get_obs=lambda:obs,move_to=stop_after_command)
        sk=Skills(api,{},"object",None,SimpleNamespace(candidates=lambda _:[]),ik=PandaIK(xml))
        sk.names={"a2":"basket","a4":"alphabet soup"};sk.ids={k:k for k in sk.names};sk._scene=lambda *_,**kw:scene
        with patch("skills_v2.public_panda_surface",return_value=SimpleNamespace(render=lambda o:depth)):
            opts=sk.grasp_options("a4","can")
            self.assertEqual(len(opts),2)
            self.assertTrue(all(v["source"]=="observed cylinder" and v["extra_macro_cost"]==0 for v in opts))
            self.assertEqual(sk.plan_stats["goal_ik"],1);self.assertEqual(sk.plan_stats["object_collisions"],1)
            with self.assertRaises(RecordedCommand):sk.pick("a4","can",grasp_rank=1)
        self.assertEqual(len(calls),1)
        np.testing.assert_allclose(calls[0][0],opts[1]["pre_xyz"])
        self.assertEqual(calls[0][1]["gripper"],-1)

    def test_confirmed_payload_detours_only_when_the_entire_route_is_clear(self):
        for closed_wall in (False,True):
            r,sk,tid,_,events=fixture()
            with patch("panda_self_depth.public_panda_surface",return_value=IdealFingerCamera()):
                self.assertTrue(sk.pick(tid,"can"))
            start=measured_pose(sk.obs);goal=translated(start,np.array([.16,0.,0.]))
            held=sk.held;payload=(held.offset[:2],held.radius,held.below[1],held.above)
            reach=.14 if closed_wall else .008
            low,top=(start[2,3]-.035,start[2,3]+(.11 if closed_wall else -.018))
            y,z=np.meshgrid(np.arange(-reach,reach+.002,.003),np.arange(low,top+.002,.003))
            wall=np.column_stack((np.full(y.size,start[0,3]+.075),y.ravel(),z.ravel()))
            original=sk._motion_cloud
            sk._motion_cloud=lambda ignored:np.vstack((original(ignored),wall))
            prior=sk.turns;ok=sk._carry_across(goal,sk._carried(),payload,())
            self.assertEqual(ok,not closed_wall)
            self.assertTrue(sk.holding(tid))
            self.assertEqual(sk.turns-prior,0 if closed_wall else 3)
            routed=[e for e in events if e["kind"]=="motion_check" and e["phase"]=="carry_detour"]
            if closed_wall:
                self.assertTrue(any(e["status"]=="rejected" for e in routed))
            else:
                self.assertEqual([e["status"] for e in routed],["planned","arrived","arrived","arrived"])
                np.testing.assert_allclose(r.xyz,goal[:3,3])

    def test_archived_bowl_correction_and_stalled_negative(self):
        trial=Path(os.environ.get("S24_BOWL_TRIAL",COURSE/"course_cache/agent-rsi/plan-a-20261202/s23-reference/first-start-and-combined-report/trials/1"))
        if not trial.is_dir():self.skipTest("Optional archived bowl poses are unavailable")
        cmd=json.loads((trial/"commands.json").read_bytes())
        e=next(json.loads(line) for line in (trial/"measurements.jsonl").read_bytes().splitlines()
               if json.loads(line)["kind"]=="contact")
        goal=np.eye(4);goal[:3,3]=e["goal_xyz"];goal[:3,:3]=Rotation.from_quat(e["goal_quat_xyzw"]).as_matrix()
        measured=[np.array(cmd[2]["eef"]),np.array(e["eef_xyz"])]
        self.assertAlmostEqual(np.linalg.norm(measured[-1]-goal[:3,3]),.012653,places=5)
        for outcome,ok,n in (("converging",True,3),("stalled",False,2),("out_of_budget",False,2),
                             ("still_short",False,3),("lost",False,2)):
            r,sk,tid,_,events=fixture()
            sk.names[tid]="black bowl"; r.xyz=np.array(cmd[1]["eef"]);r.quat=np.array(e["goal_quat_xyzw"])
            sk.max_turns=5 if outcome=="out_of_budget" else 15
            checks=[]
            def safe(*args,**kw):checks.append(r.step);return True,True
            sk._ok_path=safe
            samples=[measured[0],measured[0] if outcome=="stalled" else measured[1],
                     measured[1] if outcome=="still_short" else goal[:3,3]+[.0118,0,0]]
            def sampled(*args,**kw):
                r.xyz=samples[r.step];r.step+=1
                if outcome=="lost" and r.step==2:sk.ids[tid]="disappeared"
            r.move_to=sampled
            actual=sk._move(goal,[r.object],phase="grasp_contact",focus=tid,kind="rim")
            self.assertEqual((actual,sk.turns),(ok,n),outcome)
            note=[v for v in events if v["kind"]=="motion_check"][-1]
            self.assertEqual(note["status"],"arrived" if ok else ("rejected" if outcome=="lost" else "failed"))
            if ok:self.assertLessEqual(note["residual_m"],POS_TOL)
            else:self.assertGreater(note["residual_m"],POS_TOL)
            self.assertEqual(checks,list(range(n)))


class ArchivedTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.obs,cls.scenes=archived_lift()

    def test_motion_evidence_keeps_the_old_support_and_neighboring_roles(self):
        obs,scenes=self.obs,self.scenes
        old=next(v for v in scenes[52]["instances"] if v["id"]=="a1")
        current=next(v for v in scenes[59]["instances"] if v["id"]=="a1")
        support=geometry.table_height(geometry.rgbd_cloud(obs[52],[old]),geometry.points(old))
        prior=carry_reference(obs[52],old,support);prior["eef_pose"]=measured_pose(obs[52])
        prior["aliases"]={o["id"]:geometry.mask(o) for o in scenes[52]["instances"] if o["id"]!="a1"}
        sk=Skills(SimpleNamespace(get_obs=lambda:obs[59]),{},"spatial",None,ik=IKFixture())
        sk.names={"a1":"black bowl","a4":"plate"};sk.ids={"a1":"a1","a4":"a4"}
        sk._scene=lambda:scenes[59];sk.carry_surface_reference=prior;sk.grip=1
        # RGB-D at the old pixel was 7.7 mm above the table. It stays in its original world location.
        def point(o,x,y):
            m=np.zeros_like(o["depth"]["agentview"].squeeze(),dtype=bool);m[y,x]=True
            return geometry.rgbd_cloud(o,[{"mask":~m}],stride=1)[0]
        source=point(obs[52],68,155);obstacle=point(obs[59],66,150)
        self.assertLess(abs(source[2]-support-.00768),.0001)
        sk.held=SimpleNamespace(track_id="a1")
        sk.hold_verified=False
        self.assertLess(np.linalg.norm(sk._motion_cloud([current])-obstacle,axis=1).min(),1e-7)
        sk.hold_verified=True
        added,guard=sk._moving_aliases(current,scenes[59]["instances"],prior,{"a4"})
        self.assertTrue(added[150,66])
        self.assertLess(np.linalg.norm(guard-source,axis=1).min(),1.e-7)
        present=sk._motion_cloud([current])
        self.assertGreater(np.linalg.norm(present-obstacle,axis=1).min(),.002)
        self.assertLess(np.linalg.norm(present-source,axis=1).min(),1.e-7)
        plate=next(v for v in scenes[59]["instances"] if v["id"]=="a4")
        self.assertFalse((added&geometry.mask(plate)).any())
        # Assigning the overlapping mask a confirmed second role, a stationary background,
        # lacking its source mask, or a conflicting measured hand translation each veto it.
        def fresh(p,roles):return sk._moving_aliases(current,scenes[59]["instances"],p,roles)[0][150,66]
        self.assertFalse(fresh(prior,{"a4","a7"}))
        unknown=dict(next(v for v in scenes[59]["instances"] if v["id"]=="a7"),id="new-mask-only")
        contested=[*scenes[59]["instances"],unknown]
        self.assertFalse(sk._moving_aliases(current,contested,prior,{"a4"})[0][150,66])
        self.assertFalse(fresh(dict(prior,depth=obs[59]["depth"]["agentview"].squeeze()),{"a4"}))
        self.assertFalse(fresh(dict(prior,aliases={}),{"a4"}))
        self.assertFalse(fresh(dict(prior,eef_pose=translated(prior["eef_pose"],np.array([.03,0.,0.]))),{"a4"}))


if __name__=="__main__":unittest.main(verbosity=2)
