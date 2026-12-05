"""Public archived engineering observations and sensor fixtures. No simulator is instantiated."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

STAGE=Path(__file__).resolve().parent
COURSE=next(p for p in STAGE.parents if (p/"course_resource").is_dir())
sys.path.insert(0,str(COURSE/"course_resource"/"Group Project"/"libero-rsi-bench"))
from contracts import PandaIK,measured_pose
from skills_v2 import Skills,Held,opening,position,translated,footprint,carry_reference,EYE_FROM_SITE
from providers import grasp_geometry as geo
from process_eval import lift as score_lift,PASS
from copy import deepcopy

class NoSamples:
    def candidates(self,points):return []

class Intercepted(Exception):pass

class Archive:
    codes={1:"001",2:"003",5:"026",6:"028"}
    def __init__(self,trial):
        self.path=COURSE/"course_cache/agent-rsi/plan-a-20261202/s24-eight-public/episodes/trials"/str(trial)
        self.assets=STAGE.parent/"evidence"
        if not (self.path/"measurements.jsonl").is_file():raise unittest.SkipTest("Public engineering archive unavailable")
        self.events=list(map(json.loads,(self.path/"measurements.jsonl").read_bytes().splitlines()))
        self.cmds=json.loads((self.path/"commands.json").read_bytes())
        self.views=[json.loads(f.read_bytes()) for f in sorted(self.path.glob("visual-*.json"))]
        self.depth={}
        for view in ("fixed","wrist"):
            with np.load(self.assets/f"s24-dev{self.codes[trial]}-{view}.npz",allow_pickle=False) as z:
                self.depth[view]={int(k[1:]):z[k] for k in z.files}
        self.log=[];self.step=0;self.cache={}
    def at(self,step):
        if step not in self.cache:
            folder=self.path/"public"/f"s{step:04d}"
            obs=json.loads((folder/"robot.json").read_bytes())
            with np.load(folder/"geometry.npz",allow_pickle=False) as p:
                for q in ("depth","camera_intrinsics","camera_extrinsics"):
                    obs[q]={v:p[q+"_"+v] for v in ("agentview","wrist","robot0_eye_in_hand") if q+"_"+v in p}
            self.cache[step]=obs
        return self.cache[step]
    def get_obs(self):return self.at(self.step)
    def scene(self,step,view="agentview"):
        return next(v["result"] for v in self.views if v["step"]==step and v["view"]==view)
    def track(self,step,tid):return next(v for v in self.scene(step)["instances"] if v["id"]==tid)
    def stop(self,*args,**kw):self.log.append((self.step,args,kw));raise Intercepted()
    move_to=close_gripper=open_gripper=stop
    def skills(self,step,task):
        self.step=step;sk=Skills(self,{},task,None,NoSamples(),None,PandaIK(self.assets/"s23-panda-robot.xml"))
        sk.names={e["track_id"]:e["query"] for e in self.events if e["kind"]=="identity" and e["step"]<=step}
        sk.ids={k:k for k in sk.names}
        sk.turns=sum(c["step"]<step for c in self.cmds)
        sk._scene=lambda view="agentview",queries=None:self.scene(self.step,view)
        return sk
    def render_fixed(self):
        return patch("skills_v2.public_panda_surface",return_value=SimpleNamespace(render=lambda obs:self.depth["fixed"][self.step]))
    def render_wrist(self):
        return patch("panda_self_depth.public_panda_surface",return_value=SimpleNamespace(render=lambda obs:self.depth["wrist"][self.step]))
    def chosen(self):return next(e["chosen"] for e in self.events if e["kind"]=="grasp_plan" and e["status"]=="selected")


def pick_replay(n,*,refuse_all=False):
    a=Archive(n);steps={1:[0,19,29,37],2:[0,38,53],5:[25,44]}[n]
    sk=a.skills(steps[0],"object" if n==5 else "spatial")
    ev=[];sk.observer=ev.append;log=[]
    row=next(e for e in a.events if e["kind"]=="grasp_plan" and e["status"]=="selected")
    def pose(v,name):
        g=np.eye(4);g[:3,3]=v[name+"_xyz"];g[:3,:3]=Rotation.from_quat(v[name+"_quat_xyzw"]).as_matrix();return g
    options=[(pose(v,"pre"),pose(v,"contact"),v["width_m"],v["source"],None) for v in row["options"]]
    sk._select=lambda obj,kind,approach:(options,True)
    def dispatch(command):
        index=steps.index(a.step)
        log.append(dict(step=a.step,command=list(command),previously_recorded=index<len(steps)-1))
        if index==len(steps)-1:raise Intercepted()
        expected=next(v["command"] for v in a.cmds if v["step"]==a.step)
        assert np.allclose(expected,command,atol=1e-6),(command,expected)
        a.step=steps[index+1]
    a.move_to=lambda *xyz,**r:dispatch([*xyz,r["rx"],r["ry"],r["rz"],r["gripper"]])
    a.close_gripper=lambda:dispatch([*a.get_obs()["eef_pos"],1.])
    a.open_gripper=lambda:dispatch([*a.get_obs()["eef_pos"],-1.])
    if refuse_all:
        check=sk._ok_path
        def unsafe(*args,**kw):
            if a.step==44 and kw.get("contact") is not None:
                sk._path_reason="injected second physical obstruction";return True,False
            return check(*args,**kw)
        sk._ok_path=unsafe
    with a.render_fixed(),a.render_wrist():
        try:sk.pick(row["track_id"],"can" if n==5 else "rim")
        except Intercepted:pass
    return ev,log


def basket_replay():
    a=Archive(6);sk=a.skills(76,"object");ev=[];sk.observer=ev.append
    lift=next(e for e in a.events if e["kind"]=="lift")
    tid=lift["track_id"];obj=a.track(76,tid);before=a.track(70,tid);basket=a.track(76,"a3")
    fit=geo.cylinder_fit(geo.points(before));r=max(footprint(obj),fit.radius+fit.uncertainty)
    sk.held=Held(tid,"alphabet soup","can",position(obj)-np.asarray(sk.obs["eef_pos"]),r,lift["below_interval_m"],
                  max(.003,np.quantile(geo.points(obj)[:,2],.97)-sk.obs["eef_pos"][2]+.004),opening(sk.obs))
    sk.grip=1;sk.hold_verified=True;sk.carry_surface_reference=carry_reference(a.at(70),before,lift["table_z_m"])
    legacy=geo.container_geometry(basket);original={}
    for n in (15,151):
        low,hi=legacy.hull.min(0),legacy.hull.max(0)
        xx,yy=np.meshgrid(np.linspace(low[0],hi[0],n),np.linspace(low[1],hi[1],n))
        cells=np.column_stack((xx.ravel(),yy.ravel()));inside=cells[legacy.margin(cells)>=r+.003]
        original[n]=dict(cells=n*n,inside=len(inside),floor=sum(legacy.supports(p,r) for p in inside))
    with a.render_fixed():
        fixed=sk._container("a3",basket,tid)
        try:sk.place(tid,"a3")
        except Intercepted:pass
    return dict(radius=r,legacy=original,opening_bounds=[fixed.hull.min(0),fixed.hull.max(0)],
                fixed_floor=fixed.support_z,events=ev,commands=a.log)


def basket_points():
    axis=np.linspace(-.075,.075,51);z=np.linspace(.005,.130,17)
    side,up=np.meshgrid(axis,z);line=np.ones(side.size)*.075
    walls=np.vstack([np.column_stack((side.ravel(),q*line,up.ravel())) for q in (-1,1)]+
                    [np.column_stack((q*line,side.ravel(),up.ravel())) for q in (-1,1)])
    x,y=np.meshgrid(np.arange(-.070,.071,.004),np.arange(-.070,.071,.004))
    floor=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.005)))
    edge=walls[abs(walls[:,2]-.130)<.0001]
    return dict(id="basket",label="basket",points=np.vstack((walls,edge,edge,floor))),floor


class CandidateAndRim(unittest.TestCase):
    def test_actual_bowls_safe_next_macro_and_can_alternative(self):
        for n,last,queried in ((1,37,"lift"),(2,53,"close"),(5,44,"alternate")):
            ev,log=pick_replay(n)
            self.assertEqual(log[-1]["step"],last)
            self.assertFalse(log[-1]["previously_recorded"])
            self.assertFalse(any(e["kind"]=="lift" for e in ev))
            if queried=="close":self.assertEqual((len(log[-1]["command"]),log[-1]["command"][-1]),(4,1.))
            if queried=="lift":
                old=Archive(1).at(last)["eef_pos"]
                np.testing.assert_allclose(np.asarray(log[-1]["command"][:3])-old,[0.,0.,.032])
                self.assertEqual(log[-1]["command"][-1],1.)
                stopped=next(e for e in ev if e["kind"]=="grip_observation")
                self.assertTrue(stopped["rim_test_pending"]);self.assertIsNone(stopped["closed_wrist"])
            if queried=="alternate":
                alt=next(e for e in ev if e.get("phase")=="alternate")
                self.assertEqual(alt["requested_rank"],1);np.testing.assert_allclose(log[-1]["command"][:3],alt["pre_xyz"])
        ev,log=pick_replay(5,refuse_all=True)
        self.assertTrue(all(l["previously_recorded"] for l in log))
        self.assertFalse(any(e.get("phase")=="alternate" for e in ev))

    def test_public_motion_not_uncertain_wrist_or_single_point_sets_stage_three(self):
        from test_skills_v2 import MultiObjectRobot,MultiObjectVision,GraspFixture,IKFixture
        for outcome in ("held","stationary","empty"):
            class Robot(MultiObjectRobot):
                def close_gripper(self):
                    super().close_gripper()
                    if outcome=="empty":self.jaw=.0004
                    return self.get_obs()
            r=Robot("spatial");r.carry=outcome!="stationary"
            ev=[];sk=Skills(r,{},"spatial",MultiObjectVision(r),GraspFixture(),ev.append,IKFixture())
            p=sk.locate("plate");h=sk.locate("ramekin");tid=sk.locate("black bowl",between=(p,h))
            sk._check_wrist=lambda *args:None
            self.assertEqual(sk.pick(tid,"rim"),outcome=="held")
            self.assertEqual(sk.holding(),outcome=="held");self.assertNotIn("open",[k for k,_ in r.history])
            rows=[e for e in ev if e["kind"]=="lift"]
            if outcome=="empty":self.assertEqual(rows,[]);continue
            e=rows[-1];self.assertIsNone(e["closed_wrist"]);self.assertIsNone(e["wrist_between"])
            self.assertEqual(score_lift(e)==PASS,outcome=="held")
            if outcome=="held":
                for wrong in ("swapped","same_step","empty","unmatched_hand","collapsed_surface","missing","fake_band"):
                    bad=deepcopy(e);pr=bad["rim_motion"]
                    if wrong=="swapped":pr["raised_id"]="other"
                    if wrong=="same_step":pr["source_step"]=bad["step"]
                    if wrong=="empty":bad["opening_m"]=.0004
                    if wrong=="unmatched_hand":bad["eef_after_xyz"][1]+=.045
                    if wrong=="collapsed_surface":pr["after_surface_xyz"]=[pr["after_surface_xyz"][0]]*64
                    if wrong=="missing":del pr["source_camera"]
                    if wrong=="fake_band":bad["below_interval_m"][1]+=.015
                    self.assertNotEqual(score_lift(bad),PASS,wrong)


class BasketEvidence(unittest.TestCase):
    def test_archived_chosen_survey_is_not_a_floor_measurement(self):
        r=basket_replay()
        self.assertEqual(r["legacy"][15],dict(cells=225,inside=81,floor=0))
        self.assertEqual(r["legacy"][151]["floor"],0)
        self.assertIsNone(r["fixed_floor"]);self.assertEqual(len(r["commands"]),1)
        self.assertEqual(r["commands"][0][2]["gripper"],1)
        self.assertEqual(next(e["status"] for e in r["events"] if e["kind"]=="basket_survey"),"planned")
        self.assertFalse(any(e["kind"]=="release" for e in r["events"]))

    def test_local_floor_coverage_wall_occlusion_and_high_step(self):
        obj,floor=basket_points();eye=np.array([0.,0.,.31]);center=np.zeros(2);rad=.0344
        def build(visible,material,origin=eye):return geo.measured_basket(obj,[(origin,visible,material)])
        good=build(floor,floor)
        self.assertAlmostEqual(good.support_z,.005,places=4);self.assertTrue(good.supports(center,rad))
        self.assertIsNotNone(good.spot(rad))
        self.assertFalse(good.supports(np.array([.066,0.]),rad))
        missing=floor[np.linalg.norm(floor[:,:2],axis=1)>.025]
        self.assertFalse(build(missing,missing).supports(center,rad))
        raised=floor.copy();raised[:,2]+=.060
        self.assertIsNone(build(raised,raised).support_z)
        self.assertFalse(build(np.vstack((floor,raised)),floor).supports(center,rad))
        self.assertIsNone(build(floor,floor,np.array([0.,.40,.140])).support_z)

    def test_calibrated_wrist_view_registers_basket_and_rejects_duplicate_masks(self):
        from test_skills_v2 import FabricatedRobot,IKFixture,GraspFixture,VisionFixture
        obj,_=basket_points();r=FabricatedRobot();r.xyz=np.array([-.05,0.,.20])
        sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),ik=IKFixture());obs=r.get_obs()
        k=np.array([[100.,0.,63.],[0.,100.,64.],[0.,0.,1.]])
        axes=np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        pose=measured_pose(obs);eye=pose[:3,3]+pose[:3,:3]@EYE_FROM_SITE
        yy,xx=np.indices((128,128));ray=np.stack(((xx-63)/100,(yy-64)/100,np.ones_like(xx)),axis=-1)@(pose[:3,:3]@axes).T
        top=(.13-eye[2])/ray[:,:,2];base=(.005-eye[2])/ray[:,:,2]
        q=eye+top[:,:,None]*ray;p=eye+base[:,:,None]*ray
        ring=(np.abs(q[:,:,:2]).max(axis=2)>=.070)&(np.abs(q[:,:,:2]).max(axis=2)<=.075)
        interior=(np.abs(q[:,:,:2]).max(axis=2)<.070)&(np.abs(p[:,:,:2]).max(axis=2)<.075)
        d=np.where(ring,top,np.where(interior,base,4.));m=ring|interior
        obs["depth"]["wrist"]=d;obs["camera_intrinsics"]["robot0_eye_in_hand"]=k
        r.get_obs=lambda:obs;item=dict(id="w1",label="basket",mask=m);sk._scene=lambda *a:dict(instances=[item])
        with patch("skills_v2.public_panda_surface",return_value=SimpleNamespace(render=lambda o:np.full_like(d,5.))):
            view=sk._wrist_basket_measurement("b",obj,obj);self.assertIsNotNone(view)
            box=geo.measured_basket(obj,[view]);self.assertTrue(box.supports(np.zeros(2),.0344))
            sk._scene=lambda *a:dict(instances=[item,dict(item,id="w2")]);self.assertIsNone(sk._wrist_basket_measurement("b",obj,obj))

    def test_cached_overhead_floor_requires_same_outline_after_transport(self):
        from test_skills_v2 import FabricatedRobot,IKFixture,GraspFixture,VisionFixture
        r=FabricatedRobot();sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),ik=IKFixture())
        obj,floor=basket_points();obj["mask"]=np.ones((3,3),bool);rim=geo.basket_rim(obj)
        empty=np.empty((0,3));eye=np.array([0.,0.,.3]);sk._basket_world_view=lambda *a:(eye,empty,empty)
        # Add edge samples along the same face; the unchanged physical outline should register.
        vertices=np.vstack((rim[0],(rim[0][0]+rim[0][1])/2))
        sk._basket_views={"b":(vertices,rim[2],obj["id"],(eye,floor,floor))}
        self.assertTrue(sk._container("b",obj).supports([0,0],.0344))
        moved=dict(obj,points=obj["points"]+[.030,0,0])
        self.assertIsNone(sk._container("b",moved).support_z);self.assertNotIn("b",sk._basket_views)


if __name__=="__main__":unittest.main(verbosity=2)
