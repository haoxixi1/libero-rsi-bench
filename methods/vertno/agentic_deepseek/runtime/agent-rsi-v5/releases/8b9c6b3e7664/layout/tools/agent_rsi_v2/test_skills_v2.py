"""Offline regressions with fabricated sensor measurements. Run python -B test_skills_v2.py."""
import sys
from pathlib import Path
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[1]/"course_resource"/"Group Project"/"libero-rsi-bench"
if (BENCH/"harness").is_dir():
    sys.path.insert(0,str(BENCH))

from contracts import GripperCalibration, measured_pose, transform
from package_evidence import joined_package_words
from policy_review_v2 import load_task
from panda_self_depth import self_matches
from policy_v2 import Policy, task_for_instruction
from process_eval import ProcessObserver, measured_lower_occlusion
from providers.vision import selected
from providers.grasp import GraspClient
from providers.grasp_geometry import (between, container_geometry, cylinder_fit, drawer_geometry, path_clear, rim_options,
                                     wrist_confirmation)
from skills_v2 import (Held, Skills, approach_drift, carried_measurement, fits_wrist_mask, footprint, lift_target_mask,
                       opening, package_fragment_turn, position, release_gate, translated, wrist_surface_resolved)


def instance(key,category,pts=None,mask=None):
    return {"id":key,"label":category,"categories":[category],"bbox":[0,0,45,40],"score":.96,
            "points":np.array(pts,float) if pts is not None else [],"mask":mask}


def cylinder(cx,cy,z=.70,r=.023,h=.052,arc=2*np.pi):
    th,hh=np.meshgrid(np.linspace(-arc/2,arc/2,52),np.linspace(0,h,13))
    return np.stack([cx+r*np.cos(th),cy+r*np.sin(th),z+hh],axis=-1).reshape(-1,3)


def receptacle(cx,cy,half=.076,bottom=.701):
    grid=np.linspace(-half,half,19)
    x,y=np.meshgrid(grid,grid)
    z=np.where(np.maximum(abs(x),abs(y))>half-.005,bottom+.022,bottom)
    return instance("basket-a","basket",np.stack((x+cx,y+cy,z),axis=-1).reshape(-1,3))


def wrist_frame(inside=True,hide_finger=False,depth_offset=0.):
    left=np.zeros((48,64),bool);right=left.copy();can=left.copy()
    left[14:35,17:23]=1;right[14:35,40:46]=1
    if inside:can[19:32,24:39]=1
    else:can[17:32,1:11]=1
    ds=np.full(left.shape,.65)
    ds[left|right]=.084;ds[can]=.084+depth_offset
    items=[instance("w-left","gripper finger",mask=left),instance("w-product","can",mask=can)]
    if not hide_finger:items.append(instance("w-right","gripper finger",mask=right))
    return {"instances":items,"labels":{"alphabet soup":{"status":"accepted","id":"w-product",
                                                       "evidence":{"words":"alphabet soup"}}}},ds


class IdealFingerCamera:
    """Analytic finger solids for the ideal plant; gives the production depth gate an independent robot model."""
    k=np.array([[100.,0.,79.],[0.,100.,64.],[0.,0.,1.]])
    shape=(128,160)

    def render(self,obs):
        q=np.asarray(obs["gripper_qpos"])
        yy,xx=np.indices(self.shape)
        rays=np.stack((-(yy-64.)/100.,-(xx-79.)/100.,np.ones(self.shape)),axis=-1)
        rays=np.where(abs(rays)<1e-9,1e-9,rays)
        origin=np.array([.05,-q.mean(),-.0934])
        depth=np.full(self.shape,8.)
        for joint,side in zip(q,(1,-1)):
            middle=np.array([0.,joint-q.mean()+.0035*side,-.017])
            half=np.array([.008,.004,.024])
            a=(middle-half-origin)/rays
            b=(middle+half-origin)/rays
            entry=np.min([a,b],axis=0).max(axis=2)
            stop=np.max([a,b],axis=0).min(axis=2)
            depth=np.where((entry>0)&(entry<=stop),np.minimum(depth,entry),depth)
        return depth

    def observe(self,robot):
        from scipy.ndimage import minimum_filter
        q=[robot.jaw/2,-robot.jaw/2]
        depth=self.render({"gripper_qpos":q})
        rot=Rotation.from_quat(robot.quat).as_matrix()
        eye=robot.xyz+rot@np.array([.05,0,-.097])
        items=getattr(robot,"pool",[robot.object])
        layers=[]
        for item in items:
            pc=(np.asarray(item["points"])-eye)@rot
            pc=pc[(pc[:,2]>.02)&(pc[:,2]<.7)]
            x=np.rint(79-100*pc[:,1]/pc[:,2]).astype(int)
            y=np.rint(64-100*pc[:,0]/pc[:,2]).astype(int)
            use=(x>=0)&(x<self.shape[1])&(y>=0)&(y<self.shape[0])
            layer=np.full(self.shape,np.inf)
            np.minimum.at(layer,(y[use],x[use]),pc[use,2])
            # One point sample covers its neighbouring pixel footprint in the synthetic camera.
            layer=minimum_filter(layer,size=3)
            layers.append((item,layer))
            depth=np.minimum(depth,layer)
        visible=[instance("w-"+obj["id"],obj["label"],mask=(layer==depth)&np.isfinite(layer))
                 for obj,layer in layers if np.any((layer==depth)&np.isfinite(layer))]
        return depth,visible


def cabinet_scene():
    rng=np.random.default_rng(18)
    hs=[]
    for i,z in enumerate((.76,.82,.88)):
        pp=np.column_stack([rng.uniform(-.003,.003,120),rng.uniform(-.032,.032,120),z+rng.uniform(-.003,.003,120)])
        hs.append(instance("h"+str(i),"drawer handle",pp))
    front=np.column_stack([rng.normal(.035,.001,670),rng.uniform(-.14,.14,670),rng.uniform(.733,.916,670)])
    # A denser side panel and shelf must not become the drawer's pull axis.
    side=np.column_stack([rng.uniform(.035,.19,2400),rng.normal(.087,.001,2400),rng.uniform(.733,.916,2400)])
    shelf=np.column_stack([rng.uniform(.035,.19,900),rng.uniform(-.12,.12,900),rng.normal(.734,.001,900)])
    cab=instance("cab","cabinet",np.vstack([front,side,shelf]))
    return hs,cab


def team_actions(robot,policy,cap):
    """Use the group's real threaded RobotCodeAPI and its pre-act macro cap."""
    used=0
    policy.reset({"instruction":robot.instruction,"max_macro_turns":cap})
    try:
        while used<cap:
            action,cost=policy.act(robot.get_obs())
            inc=cost["macro_turn_increment"]
            if inc==0:break
            if inc!=1:raise AssertionError("Each physical robot command must count once")
            used+=inc
            if len(action)==4:
                if action[-1]>0:robot.close_gripper()
                else:robot.open_gripper()
            else:
                robot.move_to(*action[:3],rx=action[3],ry=action[4],rz=action[5],gripper=action[-1])
    finally:policy.close()
    return used


class GraspFixture:
    def __init__(self):self.calls=0

    def candidates(self,pc):
        self.calls+=1
        c=cylinder_fit(pc)
        if not c:return []
        low,high=np.quantile(pc[:,2],[.04,.96])
        grip=np.r_[c.xy,max(low+.008,high-min(.026,.35*(high-low)))]
        approach=np.diag([1.,-1.,-1.])
        return [(transform(approach,grip-GripperCalibration().gen_tcp_depth_m*approach[:,2]),.91)]


class IKFixture:
    def feasible(self,goal,obs):
        return np.linalg.norm(goal[:3,3]-obs["eef_pos"])<.60


class FabricatedRobot:
    """Produces known pose/shape translations so the actual skill gates can be exercised."""
    def __init__(self,carry=True,offset_m=0.,drawer=False,move_drawer=True):
        self.step=0;self.xyz=np.array([-.08,.0,.90]);self.quat=Rotation.from_euler("x",180,degrees=True).as_quat()
        self.jaw=.08;self.grab=None;self.carry=carry;self.offset_m=offset_m;self.drawer=drawer
        self.move_drawer=move_drawer;self.history=[]
        self.object=instance("a-product","can",cylinder(-.10,0.))
        self.basket=receptacle(.09,0.)
        self.handles,self.cabinet=cabinet_scene()
        self.instruction="open the middle drawer of the cabinet" if drawer else "pick up the alphabet soup and place it in the basket"

    def get_obs(self):
        d=np.full((64,80),.4)
        w=wrist_frame()[1] if self.drawer else IdealFingerCamera().observe(self)[0]
        return {"step":self.step,"remaining_steps":450-self.step,
                "instruction":self.instruction,"eef_pos":self.xyz.tolist(),"eef_quat":self.quat.tolist(),
                "gripper_qpos":[self.jaw/2,-self.jaw/2],"joint_pos":[0.]*7,"depth":{"agentview":d,"wrist":w},
                "camera_intrinsics":{"agentview":[[75,0,40],[0,75,32],[0,0,1]],"robot0_eye_in_hand":IdealFingerCamera.k},
                "camera_extrinsics":{"agentview":transform(np.diag([1.,-1.,-1.]),[0.,0.,1.10])}}

    def move_to(self,x,y,z,rx,ry,rz,gripper):
        target=np.array([x,y,z]); self.step+=1
        if self.offset_m and self.grab=="can" and x>.04 and abs(x-self.xyz[0])<.01 and z<self.xyz[2]-.020:
            target[0]+=self.offset_m
        delta=target-self.xyz;self.xyz=target
        self.quat=Rotation.from_rotvec([rx,ry,rz]).as_quat()
        if self.grab=="can" and self.carry:self.object["points"]+=delta
        if self.grab=="handle" and self.move_drawer:self.handles[1]["points"]+=delta
        self.history.append(("move",tuple(target)))
        return self.get_obs()

    def close_gripper(self):
        self.step+=1;self.grab="handle" if self.drawer else "can";self.jaw=.016 if self.drawer else .046
        self.history.append(("close",tuple(self.xyz)));return self.get_obs()

    def open_gripper(self):
        self.step+=1
        if self.grab=="can":
            self.object["points"][:,2]+=.701-self.object["points"][:,2].min()
        self.grab=None;self.jaw=.08;self.history.append(("open",tuple(self.xyz)));return self.get_obs()


class VisionFixture:
    def __init__(self,robot,empty=False,hide_wrist=False):
        self.robot,self.empty,self.hide=robot,empty,hide_wrist
        self.resets=0

    def reset(self):self.resets+=1

    def analyze(self,obs,queries,view):
        if self.empty:return {"instances":[],"labels":{q:{"status":"unknown","id":None} for q in queries}}
        if view=="wrist":
            if not self.robot.drawer and set(queries)<= {"can","carton","black bowl","bowl"}:
                return {"instances":[] if self.hide else IdealFingerCamera().observe(self.robot)[1],"labels":{}}
            scene=wrist_frame(hide_finger=self.hide)[0]
            if self.robot.drawer:
                item=next(v for v in scene["instances"] if v["id"]=="w-product")
                item.update(label="drawer handle",categories=["drawer handle"])
                scene["labels"]={}
            return scene
        r=self.robot
        if r.drawer:return {"instances":[*r.handles,r.cabinet],"labels":{}}
        # Copy observations like the JSON RPC layer; mutations to the synthetic plant
        # must not retrospectively alter the previous sensor measurement.
        obj=dict(r.object,points=r.object["points"].copy())
        _,proof=selected("alphabet soup",{obj["id"]:{"product":"alphabet soup","visible_words":"alphabet soup",
                                                    "ocr":[{"text":"Alphabet Soup","score":.93}]}},[obj,r.basket])
        return {"instances":[obj,r.basket],"labels":{
            "alphabet soup":{"status":"accepted","id":obj["id"],"evidence":proof},
            "basket":{"status":"accepted","id":r.basket["id"],"evidence":{"category":"basket"}}}}



class MultiObjectRobot(FabricatedRobot):
    def __init__(self,task):
        super().__init__()
        self.task=task
        if task=="long":
            self.instruction="put both the alphabet soup and the tomato sauce in the basket"
            self.pool=[self.object,instance("a-tomato","can",cylinder(-.06,.105))]
            self.identities={"a-product":"alphabet soup","a-tomato":"tomato sauce"}
            self.anchors=[self.basket]
        else:
            self.instruction="pick up the black bowl between the plate and the ramekin and place it on the plate"
            bowl=instance("a-target","black bowl",cylinder(-.045,0.,r=.046,h=.029))
            distractor=instance("a-distractor","black bowl",cylinder(-.05,.17,r=.046,h=.029))
            self.pool=[bowl,distractor]
            self.anchors=[dict(receptacle(.125,0.,.083),id="a-plate",label="plate",categories=["plate"]),
                          instance("a-ramekin","ramekin",cylinder(-.18,0.,r=.024,h=.025))]
            self.identities={}
        self.handled=[]

    def closest(self):
        return min(self.pool,key=lambda v:np.linalg.norm(position(v)[:2]-self.xyz[:2]))

    def close_gripper(self):
        self.object=self.closest()
        result=super().close_gripper()
        self.handled.append(self.object["id"])
        if self.task=="spatial":self.jaw=.006
        return self.get_obs()

    def open_gripper(self):
        return super().open_gripper()


class MultiObjectVision(VisionFixture):
    def analyze(self,obs,queries,view):
        r=self.robot
        if view=="wrist":
            if set(queries)<= {"can","carton","black bowl","bowl"}:
                return {"instances":IdealFingerCamera().observe(r)[1],"labels":{}}
            s,_=wrist_frame()
            candidate=r.object if r.grab else r.closest()
            if r.task=="long":
                name=r.identities[candidate["id"]]
                s["labels"]={name:{"id":"w-product","status":"accepted","evidence":{"visible_words":name}}}
            else:
                wrist=next(i for i in s["instances"] if i["id"]=="w-product")
                wrist.update(label="black bowl",categories=["black bowl","bowl"])
                s["labels"]={"black bowl":{"id":"w-product","status":"accepted","evidence":{"mask":True}}}
            return s
        items=[dict(v,points=v["points"].copy()) for v in r.pool+r.anchors]
        identities={i:{"product":name,"visible_words":name,"ocr":[{"text":name,"score":.95}]}
                    for i,name in r.identities.items()}
        labels={}
        for query in queries:
            ids,proof=selected(query,identities,items)
            labels[query]={"status":"accepted" if len(ids)==1 else "unknown",
                           "id":ids[0] if len(ids)==1 else None,"evidence":proof}
        return {"instances":items,"labels":labels}



class InspectionRobot(FabricatedRobot):
    """A camera rendered independently from the public Panda MJCF and the course's 180° flip."""
    def __init__(self,duplicate=False):
        super().__init__()
        self.candidates=[
            instance("milk","carton",cylinder(-.080,.030)),
            instance("other","can",cylinder(-.080,-.063)),
            instance("used","can",cylinder(-.077,.107)),
            instance("target","can",cylinder(-.145,0.)),
        ]
        if duplicate:self.candidates.append(instance("twin","can",self.candidates[-1]["points"].copy()))
        self.k=np.array([[112.,0.,60.],[0.,112.,48.],[0.,0.,1.]])

    def project(self):
        rot=Rotation.from_quat(self.quat).as_matrix()
        hand=self.xyz-rot@np.array([0.,0.,.097])
        eye=hand+rot@np.array([.05,0.,0.])
        gl_camera=Rotation.from_quat([2**-.5,2**-.5,0.,0.]).as_matrix()
        public=rot@gl_camera@np.diag([-1.,-1.,-1.])
        depth=np.full((96,120),.80)
        masks=[]; yy,xx=np.indices(depth.shape)
        for item in self.candidates:
            xyz=position(item)
            relative=public.T@(xyz-eye)
            if not .055<relative[2]<.70:continue
            projected=self.k@relative
            px,py=projected[:2]/projected[2];r=max(3,.019*self.k[0,0]/relative[2])
            m=((xx-px)/r)**2+((yy-py)/r)**2<1
            if m.sum()<8:continue
            depth[m]=np.minimum(depth[m],relative[2]-.013)
            masks.append((item,m))
        return depth,masks,eye,public[:,2]

    def get_obs(self):
        obs=super().get_obs()
        obs["depth"]["wrist"]=self.project()[0]
        obs["camera_intrinsics"]["robot0_eye_in_hand"]=self.k.tolist()
        return obs


class InspectionVision(VisionFixture):
    def __init__(self,robot,need_second=True):
        super().__init__(robot)
        self.need_second=need_second;self.semantic=[];self.calls=[]

    def analyze(self,obs,queries,view):
        self.calls.append((view,tuple(queries)))
        r=self.robot
        if view=="agentview":
            readings={"milk":{"product":"milk","visible_words":"milk"},
                      "other":{"product":None,"model_category":"other","visible_words":"carrots","ocr":[]}}
            items=[dict(v,identity=readings.get(v["id"],{})) for v in r.candidates]
            return {"instances":items,"labels":{q:{"id":None,"status":"unknown","evidence":{"readings":readings}}
                                              for q in queries}}
        _,masks,eye,ray=r.project()
        items=[instance("w-"+v["id"],v["label"],mask=m) for v,m in masks]
        has_product="alphabet soup" in queries
        if has_product:self.semantic.append((eye.copy(),ray.copy()))
        can_read=has_product and (not self.need_second or len(self.semantic)>1)
        proof={"readings":{"w-target":{"product":"alphabet soup","visible_words":"alphabet soup","ocr":[]}}}
        return {"instances":items,"labels":{"alphabet soup":{"id":"w-target" if can_read else None,
                 "status":"accepted" if can_read else "unknown","evidence":proof}}}


class ManipulationRegression(unittest.TestCase):
    def test_hidden_lower_drawer_requires_current_foreground_and_a_static_plane(self):
        ref={"front_plane_point":[0.,0.,0.]};axis=[1.,0.,0.]
        proof={"step":76,"lower_valid_pixels":60,"nearer_fraction":1.,
               "lower_reference_and_observed_depth_m":[[.6,.57]]*24,
               "static_front_sample_xyz":[[.001,.01*i,.01*j] for i in range(6) for j in range(5)],
               "upper_visible_pixels":60,"upper_span_m":.06}
        self.assertTrue(measured_lower_occlusion(proof,76,ref,axis))
        for bad in (dict(proof,step=75),dict(proof,upper_visible_pixels=0),
                    dict(proof,lower_reference_and_observed_depth_m=[[.6,.6]]*24),
                    dict(proof,static_front_sample_xyz=[[.035,.03,.04]]*24),
                    dict(proof,static_front_sample_xyz=[[0.,.03,.04]]*24)):
            self.assertFalse(measured_lower_occlusion(bad,76,ref,axis))

    def test_closed_can_thin_surface_needs_exclusive_measured_support(self):
        self.assertTrue(wrist_surface_resolved(34,(1,26),34,exclusive=True,closed_can=True))
        for count,spread,total,exclusive,closed in (
                (34,(1,26),80,True,True),(34,(1,26),34,False,True),(34,(1,26),34,True,False),
                (19,(1,18),19,True,True),(33,(0,32),33,True,True),(22,(1,10),22,True,True)):
            self.assertFalse(wrist_surface_resolved(count,spread,total,exclusive=exclusive,closed_can=closed))

    def test_verified_lift_preserves_neighbor_support_and_depth_discontinuity(self):
        depth=np.full((30,40),.70)
        m=np.zeros_like(depth,dtype=bool);m[10:20,14:24]=True
        target=instance("held","bowl",mask=m);target["bbox"]=[14,10,24,20]
        another=m.copy();another[:]=False;another[13:15,26:30]=True
        nb=instance("neighbor","ramekin",mask=another);nb["bbox"]=[26,13,30,15]
        obs={"depth":{"agentview":depth},"camera_intrinsics":{"agentview":np.eye(3)},
             "camera_extrinsics":{"agentview":np.eye(4)}}
        depth[9,19]=.725
        got=lift_target_mask(obs,target,[target,nb],.60)
        self.assertTrue(got[9,16])
        self.assertFalse(got[9,19])
        self.assertFalse(got[14,25])
        self.assertFalse(got[14,26])
        self.assertFalse(got[7,16])
        on_support=lift_target_mask(obs,target,[target,nb],.698)
        np.testing.assert_array_equal(on_support,m)

    def test_cylinder_approach_rejects_real_translation_in_three_dimensions(self):
        a=instance("c","can",cylinder(.1,.2))
        nearby=instance("c","can",cylinder(.102,.201,z=.702))
        self.assertLess(approach_drift(a,nearby,"can"),.013)
        for moved in (cylinder(.12,.2),cylinder(.1,.2,z=.72)):
            self.assertGreater(approach_drift(a,instance("c","can",moved),"can"),.013)
    def setUp(self):
        renderer=patch("panda_self_depth.public_panda_surface",return_value=IdealFingerCamera())
        renderer.start()
        self.addCleanup(renderer.stop)

    def test_two_competing_depth_surfaces_cannot_ground_one_package(self):
        from providers.vision_geometry import package_surface
        mask=np.ones((12,20),dtype=bool)
        k=np.diag([180.,180.,1.])
        depth=np.ones(mask.shape)
        depth[:,:10]=.7
        kept,stats=package_surface(mask,depth,k)
        self.assertFalse(kept.any());self.assertEqual(stats["next_pixels"],120)
        depth[:,:18]=.7
        kept,stats=package_surface(mask,depth,k)
        self.assertTrue(kept[:,:18].all());self.assertFalse(kept[:,18:].any())
        self.assertEqual(stats["main_pixels"],216)

    def test_feedback_exposes_wrist_evidence_counts_and_only_public_track_ids(self):
        from feedback_v2 import public_event
        event={"kind":"wrist_geometry","query":"black bowl","track_id":"a2","reason":"two witnesses",
               "evidence":{"in_gap_pixels":21,"finger_agreement_pixels":[75,80],
                           "wrist_candidates":{"w1":17,"unrelated":92},"unexpected_field":"out of scope"}}
        payload=public_event(event,[])
        self.assertEqual(payload["evidence"],{"in_gap_pixels":21,"finger_agreement_pixels":[75,80],
                                             "wrist_candidates":{"w1":17}})
    def test_partial_word_directs_camera_and_cannot_confirm_identity(self):
        def read(words,**extra):
            return dict({"product":None,"model_category":"alphabet soup","visible_words":words,"ocr":[]},**extra)
        self.assertEqual(package_fragment_turn("alphabet soup",read("ALPHA SOU")),("alpha",20.))
        self.assertEqual(package_fragment_turn("alphabet soup",read("PHABET SOUP")),("phabet",-20.))
        self.assertEqual(package_fragment_turn("alphabet soup",read("",ocr=[{"text":"ALPH","score":.95}])),("alph",20.))
        for row in (read("SOUP"),read("ALP"),read("PHAB"),read("ALPHA PHABET"),read("ALPHA",model_category="milk"),
                    read("ALPHA",reason="contradictory_readings"),read("",ocr=[{"text":"ALPH","score":.4}]),
                    read("ALPHABET SOUP",product="alphabet soup")):
            self.assertIsNone(package_fragment_turn("alphabet soup",row))
        audit=ProcessObserver("object")
        audit({"kind":"inspection_hint","query":"alphabet soup","step":5,"track_id":"a1","partial_word":"alpha",
               "preferred_azimuth_delta_deg":23.})
        self.assertEqual(audit.result()["progress_units"],0)

    def test_followup_azimuth_uses_the_last_real_wrist_view(self):
        class Clipped(InspectionVision):
            def analyze(self,obs,queries,view):
                result=super().analyze(obs,queries,view)
                if view=="wrist" and "alphabet soup" in queries and len(self.semantic)<=2:
                    decision=result["labels"]["alphabet soup"];decision.update(id=None,status="unknown")
                    decision["evidence"]["readings"]["w-target"]={"product":None,"model_category":"alphabet soup",
                        "visible_words":self.words if len(self.semantic)==1 else "","ocr":[]}
                return result
        for words,expected in (("PHABET SOUP",-20),("ALPHA SOU",20)):
            robot=InspectionRobot();vision=Clipped(robot);vision.words=words;events=[]
            sk=Skills(robot,{},"object",vision,GraspFixture(),events.append,IKFixture())
            self.assertEqual(sk.look_closer("alphabet soup",exclude=("used",)),"target")
            xy=cylinder_fit(robot.candidates[-1]["points"]).xy
            bearings=np.array([np.arctan2(eye[1]-xy[1],eye[0]-xy[0]) for eye,axis in vision.semantic])
            self.assertEqual(len(bearings),3)
            self.assertAlmostEqual(np.rad2deg(np.unwrap(bearings[[0,-1]])[1]-bearings[0]),expected,delta=1.)
            hints=[e for e in events if e["kind"]=="inspection_hint"]
            identities=[e for e in events if e["kind"]=="identity"]
            self.assertEqual((len(hints),len(identities)),(1,1))
            self.assertLess(hints[0]["step"],identities[0]["step"])

    def test_stationary_overlapping_word_proof_and_rejections(self):
        def observation(step,angle,words,ocr):
            a=np.deg2rad(angle)
            reading={"product":None,"reason":"insufficient_readable_evidence","model_category":"alphabet soup",
                "observed_step":step,"observed_view":"wrist","visible_words":words,"ocr":[{"text":ocr,"score":.92}]}
            return {"fixed_id":"a3","wrist_id":"w1","fixed_center":[0.,0.,.3],"eye_xyz":[.16*np.cos(a),.16*np.sin(a),.42],
                    "wrist_source_camera":"wrist","wrist_source_step":step,"unique_fixed_and_wrist":True,
                    "continuous":True,"readings":{"w1":reading}}
        a,b=observation(34,114,"PHABET SOUP","PHABE"),observation(46,96,"ALPHA SOU","SOU")
        proof=joined_package_words("alphabet soup","a3",[a,b])
        self.assertEqual((proof["product"],proof["overlap"]),("alphabet soup","pha"))
        self.assertEqual(proof["prefix_step"],46)
        self.assertIsNone(joined_package_words("alphabet soup","a3",[a]))
        for bad in (dict(b,fixed_id="a4"),dict(b,continuous=False),dict(b,fixed_center=[.025,0.,.3]),
                    dict(b,eye_xyz=a["eye_xyz"]),dict(b,unique_fixed_and_wrist=False),
                    observation(46,96,"ALP SOU","SOU"),observation(46,96,"ALPHA MILK","ALPH")):
            self.assertIsNone(joined_package_words("alphabet soup","a3",[a,bad]))
        self.assertIsNone(joined_package_words("alphabet soup","a3",
            [observation(34,114,"PHABET SOU","SOU"),observation(46,96,"ALPHA SOU","SOU")]))
        self.assertIsNone(joined_package_words("alphabet soup","a3",
            [observation(34,114,"PHABET SOUP","OUP"),b]))
        prefix=observation(40,96,"ALPHA SOU","SOU")
        suffix=observation(82,114,"PHABET OUP","PHABET OUP")
        proof=joined_package_words("alphabet soup","a3",[prefix,suffix])
        self.assertEqual(proof["second_word_fragments"]["overlap"],"ou")
        for bad in (observation(82,114,"PHABET OUP","PHABET"),observation(82,114,"PHABET UP","PHABET UP"),
                    observation(82,114,"PHABET OUP MILK","PHABET OUP"),dict(suffix,fixed_id="another")):
            self.assertIsNone(joined_package_words("alphabet soup","a3",[prefix,bad]))

    def test_distributed_visible_surface_and_occluded_or_degenerate_patch(self):
        cal=GripperCalibration()
        depth=np.full((100,100),.35)
        cutout=np.zeros(depth.shape,bool);cutout[30:70,20:80]=True
        obs={"camera_intrinsics":{"wrist":[[100,0,50],[0,100,50],[0,0,1]]},
             "depth":{"wrist":depth},"eef_pos":[0,0,.75],"eef_quat":[0,0,0,1]}
        eye=np.array([.05,0,.75-cal.site_z_m])
        # Only the left shoulder of this large windshield-shaped mask is seen by the fixed camera.
        ys,xs=np.mgrid[36:48,23:35]
        def fixed(xx,yy):
            pts=np.stack((-(yy-50)*.0035,-(xx-50)*.0035,np.full(xx.shape,.35)),axis=-1).reshape(-1,3)
            return instance("a1","can",pts+eye)
        wrist=instance("w1","can",mask=cutout)
        self.assertIs(fits_wrist_mask(fixed(xs,ys),wrist,obs,cal),True)
        depth[cutout]=.29
        self.assertIs(fits_wrist_mask(fixed(xs,ys),wrist,obs,cal),False)
        depth[cutout]=np.nan
        self.assertIsNone(fits_wrist_mask(fixed(xs,ys),wrist,obs,cal))
        depth[cutout]=.35
        self.assertIsNone(fits_wrist_mask(fixed(xs[:1],ys[:1]),wrist,obs,cal))
        line=np.arange(27,63)
        self.assertIsNone(fits_wrist_mask(fixed(line,line+3),wrist,obs,cal))
        self.assertIs(fits_wrist_mask(fixed(xs+65,ys),wrist,obs,cal),False)

    def test_incidental_reading_requires_continuous_unmoved_uncontested_track(self):
        robot=FabricatedRobot()
        can=dict(instance("a1","can",cylinder(-.12,.03)),continuous=True)
        reading={"product":"tomato sauce","model_category":"tomato sauce","reason":"distinctive_visible_words",
                 "visible_words":"TOMATO SAUCE","ocr":[],"observed_step":0,"observed_view":"wrist"}
        wrist={"id":"w1","source_step":0};proof={"fixed_id":"a1","wrist_id":"w1","wrist_source_step":0,"wrist_source_camera":"wrist"}
        class Fixed:
            def __init__(self):self.items=[deepcopy(can)]
            def analyze(self,obs,queries,view):return {"instances":self.items,"labels":{}}
        def observed(val=None):
            vision=Fixed();events=[]
            sk=Skills(robot,{},"long",vision,GraspFixture(),events.append,IKFixture())
            sk._record_other_package("alphabet soup",can,wrist,{"w1":reading if val is None else val},proof)
            return sk,vision,events
        sk,vision,events=observed()
        self.assertEqual(sk.locate("tomato sauce"),"a1")
        self.assertEqual(events[-1]["evidence"]["wrist_source_step"],0)
        audit=ProcessObserver("long");audit(events[-1])
        self.assertEqual(audit.result()["prefix_by_target"]["tomato sauce"],1)
        self.assertFalse(Skills(robot,{},"long",vision,GraspFixture()).package_sightings)
        for change in ("missing","discontinuous","drift","conflict","duplicate"):
            sk,vision,_=observed()
            if change=="missing":vision.items=[]
            if change=="discontinuous":vision.items[0]["continuous"]=False
            if change=="drift":vision.items[0]["points"]+=.055
            if change=="conflict":vision.items[0]["identity"]={"product":"alphabet soup"}
            if change=="duplicate":vision.items.append(dict(can,id="a2",identity={"product":"tomato sauce"}))
            self.assertIsNone(sk.locate("tomato sauce"),change)
            self.assertFalse(sk.package_sightings,change)
        for invalid in (dict(reading,product=None,visible_words="MATO AUCE"),
                        dict(reading,reason="insufficient_readable_evidence"),
                        dict(reading,observed_view="agentview"),dict(reading,observed_step=-1)):
            self.assertFalse(observed(invalid)[0].package_sightings)

    def test_graspgen_origin_and_franka_axes(self):
        cal=GripperCalibration();gen=GraspFixture();obj=cylinder(-.1,.05);base,score=gen.candidates(obj)[0]
        q=Rotation.from_euler("x",180,degrees=True).as_quat()
        s=cal.from_generator(base,q,[.04,-.04])
        np.testing.assert_allclose(cal.pad_center(s),base[:3,3]+.10527314*base[:3,2],atol=1e-7)
        self.assertAlmostEqual(abs(s[:3,1]@base[:3,0]),1.)
        np.testing.assert_allclose(s[:3,2],base[:3,2])

        class Wire(GraspClient):
            def __init__(self,gripper):super().__init__();self.gripper=gripper;self.payload=None
            def _request(self,data):
                if data["action"]=="metadata":return {"gripper_name":self.gripper}
                self.payload=data
                return {"grasps":np.array([np.eye(4)]),"confidences":np.array([.8])}
        w=Wire("franka_panda")
        pose,_=w.candidates(obj)[0]
        np.testing.assert_allclose(w.payload["point_cloud"].mean(axis=0),[0]*3,atol=3e-6)
        np.testing.assert_allclose(pose[:3,3],obj.mean(axis=0),atol=3e-6)
        with self.assertRaises(ValueError):Wire("robotiq_2f_85").candidates(obj)
        self.assertEqual(w.candidates(obj[:5]),[])

    def test_cylinder_arc_rim_and_two_references(self):
        self.assertIsNone(cylinder_fit(cylinder(.1,.2,arc=np.deg2rad(25))))
        full=cylinder_fit(cylinder(.1,.2,arc=np.deg2rad(135)))
        self.assertIsNotNone(full)
        np.testing.assert_allclose(full.xy,[.1,.2],atol=.001)
        bowl=cylinder(0,0,r=.060,h=.03)
        rim=rim_options(bowl,np.array([.15,0.,.80]))
        self.assertTrue(rim)
        self.assertTrue(all(np.linalg.norm(c[:2])>.04 and width<.022 for c,n,width in rim))
        a=instance("a","plate",cylinder(-.12,0.))
        b=instance("b","ramekin",cylinder(.12,0.))
        yes=instance("right","black bowl",bowl);no=instance("other","black bowl",bowl+[0,.20,0])
        self.assertEqual(between([no,yes],a,b)["id"],"right")
        self.assertIsNone(between([yes,instance("ambiguous","black bowl",bowl+[0,.001,0])],a,b))

    def test_two_finger_image_and_depth(self):
        for inside,missing,offset,expected in ((True,False,0.,True),(False,False,0.,False),
                                             (True,True,0.,None),(True,False,.20,False)):
            s,d=wrist_frame(inside,missing,offset)
            self.assertIs(wrist_confirmation(s,{"depth":{"wrist":d}},"alphabet soup"),expected)

    def test_drawer_front_not_denser_side(self):
        handles,cab=cabinet_scene();m=drawer_geometry(handles,cab)
        self.assertIsNotNone(m);self.assertEqual(m.handle["id"],"h1");self.assertLess(m.outward[0],-.95)
        self.assertIsNone(drawer_geometry(handles[:2],cab))
        self.assertIsNone(drawer_geometry([handles[0],handles[0],handles[2]],cab))
        rear=cab["points"][:670].copy();rear[:,0]+=.043
        fit=drawer_geometry(handles,dict(cab,points=np.vstack([cab["points"],np.tile(rear,(7,1))])))
        self.assertIsNotNone(fit);self.assertLess(abs(fit.front_point[0]-.035),.007)
        normals=drawer_geometry(handles,dict(cab,points=cab["points"][670:3070]))
        self.assertIsNone(normals)

    def test_missing_contact_rejects_spurious_14cm(self):
        obj=instance("a","can",cylinder(0,0));raised=instance("a","can",obj["points"]+[0,0,.032])
        close=np.array([0,0,.745]);lift=close+[0,0,.032]
        good=carried_measurement(obj,raised,close,lift,.70,(True,True),True,.046)
        self.assertTrue(good[0]<.045<good[1])
        self.assertIsNone(carried_measurement(obj,raised,close+[0,0,.14],lift+[0,0,.14],.70,(True,True),False,.046))
        self.assertIsNone(carried_measurement(obj,raised,close,lift,.70,(True,None),True,.046))
        self.assertIsNone(carried_measurement(obj,obj,close,lift,.70,(True,True),True,.046))

    def test_release_gate_rejects_old_2015mm_and_wide_footprint(self):
        box=container_geometry(receptacle(0.,0.));obj=instance("a","can",cylinder(0.,0.,.718))
        obs=FabricatedRobot().get_obs();obs.update(eef_pos=[0.,0.,.757],gripper_qpos=[.023,-.023])
        goal=measured_pose(obs)
        h=Held("a","alphabet soup","can",position(obj)-obs["eef_pos"],footprint(obj),(.038,.041),.01,.046)
        self.assertTrue(release_gate(h,obj,box,goal,obs)[0])
        self.assertFalse(release_gate(h,obj,box,translated(goal,[.2015,0,0]),obs)[0])
        self.assertFalse(release_gate(h,obj,box,translated(goal,[.018,0,0]),obs)[0])
        h.radius=.080
        self.assertFalse(release_gate(h,obj,box,goal,obs)[0])
        self.assertFalse(release_gate(None,obj,box,goal,obs)[0])

    def test_swept_palm_and_payload(self):
        cal=GripperCalibration();a=transform(position=(0,0,.90));b=translated(a,[.13,0.,0.])
        far=np.array([[.5,.5,.4]])
        self.assertTrue(path_clear(a,b,far,cal,.08))
        self.assertFalse(path_clear(a,b,np.array([[.10,0.,.84]]),cal,.08))
        self.assertFalse(path_clear(a,b,np.array([[.10,.04,.88]]),cal,.04,payload=([0,.04],.012,.03,.002)))
        self.assertFalse(path_clear(a,b,np.empty((0,3)),cal,.08))

    def run_policy(self,robot,vision=None):
        vision=vision or VisionFixture(robot);events=[];gen=GraspFixture()
        p=Policy(vision=vision,grasps=gen,observer=events.append,ik=IKFixture())
        result=p.run_episode(robot,{"instruction":robot.instruction,"max_macro_turns":15})
        return result,events,gen

    def test_public_plant_can_pick_and_place(self):
        r=FabricatedRobot();good,ev,g=self.run_policy(r)
        self.assertTrue(good,[(e["kind"],e.get("safe_to_open"),e.get("contact")) for e in ev])
        self.assertEqual(g.calls,1);self.assertEqual(sum(k=="open" for k,p in r.history),1)
        self.assertEqual(next(e["source"] for e in ev if e["kind"]=="grip_observation"),"graspgen")
        self.assertTrue(next(e["safe_to_open"] for e in ev if e["kind"]=="delivery"))
        self.assertTrue(next(e["visible_settled"] for e in ev if e["kind"]=="settled"))
        self.assertLessEqual(len(r.history),15)
        audit=ProcessObserver("object")
        for e in ev:audit(e)
        self.assertEqual(audit.result()["progress_units"],5)

    def test_faulted_plant_never_opens(self):
        for r in (FabricatedRobot(carry=False),FabricatedRobot(offset_m=.2015)):
            result,ev,_=self.run_policy(r)
            self.assertFalse(result);self.assertTrue(any(e["kind"]=="contact" for e in ev))
            self.assertFalse(any(k=="open" for k,p in r.history))
        r=FabricatedRobot();good,ev,_=self.run_policy(r,VisionFixture(r,hide_wrist=True))
        self.assertFalse(good);self.assertFalse(any(k=="close" for k,p in r.history))

    def test_drawer_motion_against_static_handles(self):
        r=FabricatedRobot(drawer=True);ok,ev,_=self.run_policy(r)
        self.assertTrue(ok,[(e["kind"],e.get("steps")) for e in ev])
        steady=next(e for e in ev if e["kind"]=="drawer_settled")
        self.assertEqual(steady["cabinet_id"],"cab");self.assertEqual(steady["handle_id"],"h1")
        self.assertGreaterEqual(len(steady["relative_xyz"]),5)
        audit=ProcessObserver("goal")
        for e in ev:audit(e)
        self.assertEqual(audit.result()["progress_units"],5)
        r=FabricatedRobot(drawer=True,move_drawer=False);ok,ev,_=self.run_policy(r)
        self.assertFalse(ok)
        recover=next(e for e in ev if e["kind"]=="grip_recovery")
        self.assertTrue(recover["safe_to_open"]);self.assertTrue(any(k=="open" for k,p in r.history))

    def test_spatial_and_two_distinct_deliveries(self):
        for task,units,ids,cap in (("spatial",5,["a-target"],15),
                                    ("long",10,["a-product","a-tomato"],25)):
            with self.subTest(task=task):
                r=MultiObjectRobot(task);ev=[];vision=MultiObjectVision(r)
                policy=Policy(vision=vision,grasps=GraspFixture(),observer=ev.append,ik=IKFixture())
                result=policy.run_episode(r,{"instruction":r.instruction,"max_macro_turns":cap})
                self.assertTrue(result,[(e["kind"],e.get("query"),e.get("contact"),e.get("safe_to_open")) for e in ev])
                self.assertEqual(r.handled,ids)
                self.assertLessEqual(len(r.history),cap)
                observer=ProcessObserver(task)
                for e in ev:observer(e)
                self.assertEqual(observer.result()["progress_units"],units,observer.result())

    def test_empty_supported_grasp_recovers_then_retries(self):
        class MissOnce(FabricatedRobot):
            def __init__(self):super().__init__();self.missed=False
            def close_gripper(self):
                super().close_gripper()
                if not self.missed:
                    self.missed=True
                    self.grab=None
                    self.jaw=.0006
                return self.get_obs()
        class CheckedVision(VisionFixture):
            def analyze(self,obs,queries,view):
                if view=="wrist" and self.robot.missed and self.robot.jaw<.001:
                    return {"instances":[],"labels":{}}
                return super().analyze(obs,queries,view)
        r=MissOnce();events=[]
        sk=Skills(r,{},"object",CheckedVision(r),GraspFixture(),events.append,IKFixture())
        tid=sk.locate("alphabet soup")
        self.assertFalse(sk.pick(tid,"can"))
        self.assertIsNone(sk.pending);self.assertIsNone(sk.held)
        recovery=next(e for e in events if e["kind"]=="grip_recovery")
        self.assertTrue(recovery["safe_to_open"])
        self.assertGreater(r.jaw,.066)
        self.assertTrue(sk.pick(tid,"can"));self.assertEqual(sk.held.track_id,tid)

    def test_retrial_drawer_attachment_and_unsafe_unknown_payload(self):
        r=FabricatedRobot(drawer=True,move_drawer=False)
        sk=Skills(r,{},"goal",VisionFixture(r),GraspFixture(),None,IKFixture())
        self.assertFalse(sk.open_drawer(travel_m=.120));self.assertIsNone(sk.pending)
        r.move_drawer=True
        self.assertTrue(sk.open_drawer(travel_m=.120))
        self.assertLessEqual(len(r.history),15)

        class DrawerWithLooseObject(VisionFixture):
            def analyze(self,obs,queries,view):
                scene=super().analyze(obs,queries,view)
                if view=="wrist":
                    loose=next(v for v in scene["instances"] if v["label"]=="drawer handle")
                    scene["instances"].append(dict(loose,id="w-loose",label="can",categories=["can"]))
                return scene
        r=FabricatedRobot(drawer=True,move_drawer=False)
        sk=Skills(r,{},"goal",DrawerWithLooseObject(r),GraspFixture(),None,IKFixture())
        self.assertFalse(sk.open_drawer());self.assertIsNotNone(sk.pending)
        self.assertFalse(any(k=="open" for k,_ in r.history))

    def test_partial_drawer_slip_regrasp_within_fifteen_turns(self):
        class Slips(FabricatedRobot):
            def __init__(self):
                super().__init__(drawer=True);self.pulls=0;self.slipped=False
            def move_to(self,*args,**kwargs):
                if self.grab=="handle":
                    self.pulls+=1
                    if self.pulls==3:
                        self.grab=None;self.jaw=.0005;self.slipped=True
                return super().move_to(*args,**kwargs)
        class SlipView(VisionFixture):
            def analyze(self,obs,queries,view):
                if view=="wrist" and self.robot.slipped and self.robot.jaw<.0015:
                    s=wrist_frame(inside=False)[0]
                    s["instances"][-2].update(label="drawer handle",categories=["drawer handle"])
                    return s
                return super().analyze(obs,queries,view)
        r=Slips();events=[];observer=ProcessObserver("goal")
        sk=Skills(r,{"max_macro_turns":15},"goal",SlipView(r),GraspFixture(),events.append,IKFixture())
        self.assertFalse(sk.open_drawer(travel_m=.120));self.assertIsNone(sk.pending)
        self.assertTrue(sk.open_drawer(travel_m=.120));self.assertEqual(sk.turns,len(r.history));self.assertLessEqual(sk.turns,15)
        final=next(e for e in events if e["kind"]=="drawer_settled")
        relative=np.asarray(final["relative_xyz"])@final["outward_unit"]
        self.assertGreater(relative[0],.04);self.assertLess(relative[-1]-relative[0],.08)
        self.assertAlmostEqual(relative[-1],.120,places=3)
        for e in events:observer(e)
        out=observer.result();self.assertEqual(out["progress_units"],5);self.assertIsNone(out["first_failure"])
        self.assertTrue(any(e["kind"]=="grip_recovery" for e in events))
        def retry(api,skills,meta):return skills.open_drawer(travel_m=.120) or skills.open_drawer(travel_m=.120)
        r=Slips();audit=ProcessObserver("goal")
        policy=Policy(task_modules={"goal":retry},vision=SlipView(r),grasps=GraspFixture(),observer=audit,ik=IKFixture())
        self.assertEqual(team_actions(r,policy,15),14);self.assertIsNone(policy.last_episode_error)
        self.assertEqual(audit.result()["progress_units"],5)

    def test_original_robot_code_api_uses_budget_for_four_tasks(self):
        for task,cap in (("object",15),("goal",15),("spatial",15),("long",25)):
            if task in ("spatial","long"):r=MultiObjectRobot(task);v=MultiObjectVision(r)
            else:r=FabricatedRobot(drawer=task=="goal");v=VisionFixture(r)
            audit=ProcessObserver(task)
            policy=Policy(vision=v,grasps=GraspFixture(),observer=audit,ik=IKFixture())
            used=team_actions(r,policy,cap)
            self.assertEqual(used,len(r.history));self.assertLess(used,cap)
            self.assertIsNone(policy.last_episode_error)
            self.assertEqual(audit.result()["progress_units"],10 if task=="long" else 5)

    def test_drawer_true_motion_and_reference_integrity(self):
        for count in (3,4,5,6):
            r=FabricatedRobot(drawer=True);events=[]
            sk=Skills(r,{},"goal",VisionFixture(r),GraspFixture(),events.append,IKFixture())
            self.assertTrue(sk.open_drawer(travel_m=.120,pull_steps=count));self.assertEqual(len(r.history),count+5)
        for count in (2,7,True,4.0):
            r=FabricatedRobot(drawer=True)
            sk=Skills(r,{},"goal",VisionFixture(r),GraspFixture(),None,IKFixture())
            self.assertFalse(sk.open_drawer(pull_steps=count));self.assertEqual(len(r.history),0)
        class Fault(FabricatedRobot):
            def __init__(self,mode):super().__init__(drawer=True);self.mode=mode
            def move_to(self,*args,**kwargs):
                before=self.xyz.copy();result=super().move_to(*args,**kwargs);d=self.xyz-before
                if self.grab=="handle":
                    if self.mode=="wrong":self.handles[1]["points"]-=2*d
                    if self.mode=="lateral":self.handles[1]["points"][:,1]+=.035
                    if self.mode=="cabinet":self.cabinet["points"][:,0]+=.024
                    if self.mode=="landmarks":
                        for v in (self.handles[0],self.handles[2]):v["points"]+=d
                return result
            def open_gripper(self):
                result=super().open_gripper()
                if self.mode=="rebound":self.handles[1]["points"][:,0]+=.05
                return result
        for mode in ("wrong","lateral","cabinet","landmarks","rebound","stationary"):
            with self.subTest(mode=mode):
                r=Fault(mode);r.handles[1]["points"][:,0]-=.070
                if mode=="stationary":r.move_drawer=False
                audit=ProcessObserver("goal")
                sk=Skills(r,{},"goal",VisionFixture(r),GraspFixture(),audit,IKFixture())
                self.assertFalse(sk.open_drawer());self.assertLess(audit.result()["progress_units"],5)
                if mode!="rebound":self.assertLessEqual(audit.result()["progress_units"],2)

    def test_observer_recomputes_drawer_traces(self):
        r=FabricatedRobot(drawer=True);ok,ev,_=self.run_policy(r);self.assertTrue(ok)
        final=next(e for e in ev if e["kind"]=="drawer_settled")
        for mutate in ("reference","plane","hand","rollback","release","static_start"):
            audit=ProcessObserver("goal")
            for e in ev:
                if e["kind"] not in ("drawer_motion","drawer_settled"):audit(e)
            altered=deepcopy(final)
            if mutate=="reference":altered["anchors_xyz"][-1][0][1]+=.04
            if mutate=="plane":altered["front_plane_points"][-1][0]+=.04
            if mutate=="hand":altered["eef_positions"][-1]=altered["eef_positions"][-2]
            if mutate=="rollback":
                for k in ("relative_xyz","handle_xyz"):altered[k][-1][0]+=.04
            if mutate=="release":altered["jaw_openings"][-1]=.009
            if mutate=="static_start":
                for k in ("relative_xyz","handle_xyz"):altered[k]=[altered[k][-1]]*len(altered[k])
            audit(altered);self.assertLess(audit.result()["progress_units"],5,mutate)

    def test_deep_bin_drop_support_opening_and_terminal_evidence(self):
        class BinPlant(FabricatedRobot):
            def __init__(self,mode):
                super().__init__();self.mode=mode
                floors=self.basket["points"][:,2];floors[floors>.71]=.790
            def open_gripper(self):
                initial=self.jaw;result=super().open_gripper()
                if self.mode=="floating":self.object["points"][:,2]+=.04
                if self.mode=="sticky":self.grab="can"
                if self.mode=="jammed":self.jaw=initial
                return result
        for mode in ("success","floating","sticky","jammed"):
            with self.subTest(mode=mode):
                r=BinPlant(mode);events=[]
                sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),events.append,IKFixture())
                t=sk.locate("alphabet soup");b=sk.locate("basket")
                self.assertFalse(sk.holding());self.assertTrue(sk.pick(t,"can"));self.assertTrue(sk.holding(t))
                self.assertFalse(sk.holding("wrong"))
                self.assertEqual(sk.place(t,b),mode=="success");self.assertFalse(sk.holding(t))
                audit=ProcessObserver("object")
                for e in events:audit(e)
                self.assertEqual(audit.result()["progress_units"],5 if mode=="success" else 4)
                if mode=="success":
                    r.object["points"][:,0]+=.12;r.step+=1
                    self.assertFalse(sk.in_container(t,b));audit(events[-1])
                    summary=audit.result();self.assertEqual(summary["progress_units"],4)
                    self.assertEqual(summary["best_observed_by_target"]["alphabet soup"],5)
                if mode in ("jammed","floating","sticky"):
                    n=sk.turns;self.assertFalse(sk.pick(t,"can"));self.assertFalse(sk.place(t,b));self.assertEqual(sk.turns,n)

        r=FabricatedRobot(carry=False)
        sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),None,IKFixture())
        tid=sk.locate("alphabet soup")
        self.assertFalse(sk.pick(tid,"can"));self.assertIsNotNone(sk.pending)
        self.assertFalse(sk.holding());self.assertFalse(sk.holding(tid))
        n=len(r.history)
        self.assertFalse(sk.pick(tid,"can"))
        self.assertIsNone(sk.look_closer("tomato sauce"))
        self.assertFalse(sk.place(tid,"basket-a"));self.assertEqual(len(r.history),n)
        self.assertFalse(any(k=="open" for k,_ in r.history))

    def test_deep_floor_coverage_and_blocked_finger_sweep(self):
        r=FabricatedRobot();r.basket=receptacle(.09,0.,half=.041)
        xy=np.linspace(-.041,.041,24);zs=np.linspace(.706,.799,16)
        along,height=np.meshgrid(xy,zs)
        faces=[]
        for sign in (-1,1):
            side=np.full(along.shape,sign*.041)
            for x,y in ((along,side),(side,along)):
                faces.append(np.stack([.09+x,y,height],axis=-1).reshape(-1,3))
        r.basket["points"]=np.vstack([r.basket["points"],*faces])
        box=container_geometry(r.basket);self.assertTrue(box.supports([.09,0],.024))
        visible=r.basket["points"];partial=visible[(visible[:,0]<.093)|(visible[:,2]>.709)]
        partial_box=container_geometry(dict(r.basket,points=partial))
        self.assertIsNotNone(partial_box);self.assertFalse(partial_box.supports([.108,0],.010))
        sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),None,IKFixture())
        t=sk.locate("alphabet soup");b=sk.locate("basket");self.assertTrue(sk.pick(t,"can"))
        self.assertFalse(sk.place(t,b));self.assertTrue(sk.holding(t));self.assertFalse(any(k=="open" for k,_ in r.history))

    def test_preopen_drop_and_missing_release_do_not_score(self):
        class LostAtBasket(VisionFixture):
            def analyze(self,obs,queries,view):
                if view=="wrist" and obs["eef_pos"][0]>.05:return wrist_frame(inside=False)[0]
                return super().analyze(obs,queries,view)
        r=FabricatedRobot();ok,events,_=self.run_policy(r,LostAtBasket(r));self.assertFalse(ok)
        self.assertFalse(any(k=="open" for k,_ in r.history))
        self.assertFalse(next(e["wrist_before_open"] for e in events if e["kind"]=="delivery"))
        r=FabricatedRobot();ok,events,_=self.run_policy(r);self.assertTrue(ok)
        for skip,score in (("lift",2),("release",4),("settled",4)):
            audit=ProcessObserver("object")
            for e in events:
                if e["kind"]!=skip:audit(e)
            latest=events[-1]["step"];out=audit.result(end_step=latest+1)
            self.assertTrue(out["terminal_observation_unscored"]);self.assertEqual(out["progress_units"],score)
        audit=ProcessObserver("object")
        audit({"kind":"observation_gap","query":"alphabet soup","expected_stage":"S1","step":0})
        for e in events:audit(e)
        out=audit.result(end_step=events[-1]["step"])
        self.assertIsNone(out["first_failure"]);self.assertTrue(out["failure_history"])
        self.assertFalse(out["terminal_observation_unscored"])

    def test_settling_requires_two_distinct_supported_frames(self):
        class Falling(FabricatedRobot):
            def __init__(self,rebound):super().__init__();self.withdrawing=0;self.rebound=rebound
            def open_gripper(self):
                super().open_gripper();self.object["points"][:,2]+=.027;self.withdrawing=1
                return self.get_obs()
            def move_to(self,*args,**kwargs):
                obs=super().move_to(*args,**kwargs)
                if self.withdrawing:
                    z=.701 if self.withdrawing==1 or not self.rebound else .737
                    self.object["points"][:,2]+=z-self.object["points"][:,2].min();self.withdrawing+=1
                return obs
        for rebounds in (False,True):
            r=Falling(rebounds);ok,ev,_=self.run_policy(r);self.assertEqual(ok,not rebounds)
            observations=[e for e in ev if e["kind"]=="settled"]
            self.assertGreaterEqual(len(observations),2);self.assertFalse(observations[0]["visible_settled"])
            audit=ProcessObserver("object")
            for e in ev:audit(e)
            self.assertEqual(audit.result()["progress_units"],4 if rebounds else 5)
            if not rebounds:
                wrong=deepcopy(observations[-1]);wrong["prior_support_sample"]["step"]=wrong["step"]
                audit(wrong);self.assertEqual(audit.result()["progress_units"],4)

    def test_confirmations_do_not_read_packaging_and_count_actual_usage(self):
        class UsageRobot(FabricatedRobot):
            def __init__(self):super().__init__();self.usage=[]
            def record_llm_cost(self,**cost):self.usage.append(cost)
        class UsageVision(VisionFixture):
            def __init__(self,robot):super().__init__(robot);self.calls=[]
            def analyze(self,obs,queries,view):
                self.calls.append((view,tuple(queries)))
                result=super().analyze(obs,queries,view)
                result["model_usage"]=[]
                if "alphabet soup" in queries:
                    result["model_usage"]=[{"provider":"fixture","prompt_tokens":37,"completion_tokens":None}]
                return result
        r=UsageRobot();v=UsageVision(r)
        ok,events,_=self.run_policy(r,v)
        self.assertTrue(ok)
        wrists=[q for view,q in v.calls if view=="wrist"]
        self.assertEqual(wrists,[("can","carton")]*4)
        self.assertEqual(sum("alphabet soup" in q for view,q in v.calls),1)
        self.assertEqual(r.usage,[{"unique_calls":1,"total_calls":1,"prompt_tokens":37}])
        usage=[e for e in events if e["kind"]=="vision_usage"]
        self.assertEqual(len(usage),1);self.assertIsNone(usage[0]["completion_tokens"])

    def test_two_geometry_candidates_at_grasp_reject(self):
        class AmbiguousWrist(VisionFixture):
            def analyze(self,obs,queries,view):
                scene=super().analyze(obs,queries,view)
                if view=="wrist":
                    can=next(v for v in scene["instances"] if v["label"]=="can")
                    scene["instances"].append(dict(can,id="w-other"))
                return scene
        class AmbiguousFixed(VisionFixture):
            def analyze(self,obs,queries,view):
                scene=super().analyze(obs,queries,view)
                if view=="agentview":
                    can=next(v for v in scene["instances"] if v["label"]=="can")
                    scene["instances"].append(dict(can,id="a-other"))
                return scene
        for source in (AmbiguousWrist,AmbiguousFixed):
            r=FabricatedRobot();ok,events,_=self.run_policy(r,source(r))
            self.assertFalse(ok);self.assertFalse(any(k=="close" for k,_ in r.history))

    def test_partial_lift_cannot_be_released_as_supported(self):
        class PartialLift(FabricatedRobot):
            def move_to(self,x,y,z,rx,ry,rz,gripper):
                if self.grab=="can" and z>self.xyz[2]+.02:
                    z=self.xyz[2]+.008
                return super().move_to(x,y,z,rx,ry,rz,gripper)
        r=PartialLift();events=[]
        sk=Skills(r,{},"object",VisionFixture(r),GraspFixture(),events.append,IKFixture())
        tid=sk.locate("alphabet soup")
        self.assertFalse(sk.pick(tid,"can"));self.assertIsNotNone(sk.pending)
        self.assertFalse(next(e for e in events if e["kind"]=="grip_recovery")["safe_to_open"])
        self.assertFalse(any(k=="open" for k,_ in r.history))

    def test_side_view_excludes_cartons_and_used_ids_and_changes_angle(self):
        r=InspectionRobot();v=InspectionVision(r);events=[]
        sk=Skills(r,{},"object",v,GraspFixture(),events.append,IKFixture())
        self.assertEqual(sk.look_closer("alphabet soup",exclude=("used",)),"target")
        self.assertEqual(len(v.semantic),2)
        target=position(next(c for c in r.candidates if c["id"]=="target"))
        eyes=[]
        for eye,ray in v.semantic:
            eyes.append(eye)
            self.assertGreater(np.linalg.norm((eye-target)[:2]),.10)
            self.assertTrue(np.cos(np.deg2rad(59.)) < abs(ray[2]) < np.cos(np.deg2rad(49.)))
            self.assertTrue(.174 < np.linalg.norm(eye-target) < .196)
            self.assertLess(np.linalg.norm(np.cross(target-eye,ray)),.002)
        self.assertGreater(np.linalg.norm(eyes[0]-eyes[1]),.12)
        self.assertTrue(all(q==("alphabet soup",) for view,q in v.calls if view=="wrist" and "alphabet soup" in q))
        self.assertFalse(any(k!="move" for k,_ in r.history))
        self.assertLessEqual(len(r.history),3)

    def test_semantic_carton_overlap_does_not_exclude_an_occluded_can(self):
        r=InspectionRobot()
        sk=Skills(r,{},"object",InspectionVision(r),GraspFixture(),None,IKFixture())
        obscured=instance("partial","can",cylinder(-.1,0.,arc=np.deg2rad(18.)))
        obscured["categories"]=["carton","can"]
        labelled=dict(obscured,id="milk",identity={"product":"milk"})
        self.assertIsNone(cylinder_fit(obscured["points"]))
        scene={"instances":[obscured,labelled]}
        self.assertEqual([s["id"] for s in sk._inspection_candidates(scene,"alphabet soup",())],["partial"])

    def test_inspection_finds_another_checked_azimuth_and_keeps_jaws_up(self):
        r=InspectionRobot()
        sk=Skills(r,{},"object",InspectionVision(r),GraspFixture(),None,IKFixture())
        checks=[]
        def screen(pose, cloud, **kw):
            checks.append(pose.copy())
            return True,len(checks)>1
        sk._ok_path=screen
        key,route=sk._inspection_route(r.candidates[-1], np.array([1.,0.]), "alphabet soup")
        self.assertIsNotNone(key)
        self.assertEqual(len(checks),2)
        self.assertEqual(len(route),1)
        np.testing.assert_allclose(route[0],checks[-1])
        old=measured_pose(r.get_obs())[:3,:3]
        rot=route[0][:3,:3]
        arc=np.arccos(np.clip(old[:,2]@rot[:,2],-1.,1.))
        self.assertLessEqual(rot[2,0],1e-8)
        self.assertGreaterEqual(Rotation.from_matrix(rot@old.T).magnitude()+1e-8,arc)

    def test_ambiguous_milk_reading_without_own_ocr_keeps_can_for_inspection(self):
        r=InspectionRobot();sk=Skills(r,{},"object",InspectionVision(r),GraspFixture(),None,IKFixture())
        a=dict(r.candidates[1],identity={"product":"milk","model_category":"milk","ocr":[{"text":"P","score":.98}]})
        b=dict(r.candidates[3],identity={"product":"milk","model_category":"milk","ocr":[{"text":"Milk","score":.99}]})
        kept=sk._inspection_candidates({"instances":[a,b]},"alphabet soup",())
        self.assertEqual([v["id"] for v in kept],[a["id"]])

    def test_robot_depth_keeps_foreground_obstacles_and_off_grid_points(self):
        k=np.array([[100.,0.,2.],[0.,100.,2.],[0.,0.,1.]])
        obs={"camera_extrinsics":{"agentview":np.eye(4)},"camera_intrinsics":{"agentview":k}}
        depth=np.full((5,5),10.)
        depth[2,2]=.4
        cloud=np.array([[0.,0.,.4],[0.,0.,.397],[0.,0.,.403],[.004,0.,.4],[.001,0.,.4]])
        np.testing.assert_array_equal(self_matches(obs,cloud,depth),[True,False,False,False,False])

    def test_unchecked_lift_or_blocked_final_leg_cannot_start_inspection(self):
        r=InspectionRobot()
        sk=Skills(r,{},"object",InspectionVision(r),GraspFixture(),None,IKFixture())
        p=measured_pose(r.get_obs())
        for lift_is_clear in (False, True):
            def screen(pose,cloud,start=None):
                is_lift=np.allclose(pose[:2,3],p[:2,3]) and pose[2,3]>p[2,3]
                return True, bool(is_lift and lift_is_clear and start is None)
            sk._ok_path=screen
            self.assertEqual(sk._inspection_route(r.candidates[-1],np.array([1.,0.]),"alphabet soup"),(None,[]))

    def test_side_view_abstains_for_overlap_or_missing_calibration(self):
        r=InspectionRobot(duplicate=True);v=InspectionVision(r,need_second=False)
        sk=Skills(r,{},"object",v,GraspFixture(),None,IKFixture())
        self.assertIsNone(sk.look_closer("alphabet soup",exclude=("used",)))
        self.assertFalse(v.semantic)
        r=FabricatedRobot()
        v=VisionFixture(r,empty=True)
        sk=Skills(r,{},"object",v,GraspFixture(),None,IKFixture())
        self.assertIsNone(sk.look_closer("alphabet soup"));self.assertFalse(r.history)

    def test_sandbox_task_dispatch_and_distinct_packages(self):
        texts={"spatial":"pick up the black bowl between the plate and the ramekin and place it on the plate",
               "object":"pick up the alphabet soup and place it in the basket","goal":"open the middle drawer of the cabinet",
               "long":"put both the alphabet soup and the tomato sauce in the basket"}
        for t,s in texts.items():
            self.assertEqual(task_for_instruction(s),t)
            load_task((HERE/("task_"+t+".py")).read_text(encoding="utf-8"))
            r=FabricatedRobot();r.instruction=s
            ok,ev,g=self.run_policy(r,VisionFixture(r,empty=True))
            self.assertFalse(ok);self.assertFalse(r.history);self.assertEqual(g.calls,0)
        class DuplicatedScenes:
            def locate(self,q,**kw):return "basket" if q=="basket" else "same-can"
            def pick(self,*a,**kw):raise AssertionError("A duplicated physical ID reached the robot")
        run=load_task((HERE/"task_long.py").read_text(encoding="utf-8"))
        self.assertFalse(run(None,DuplicatedScenes(),{}))


if __name__=="__main__":
    unittest.main(verbosity=2)

