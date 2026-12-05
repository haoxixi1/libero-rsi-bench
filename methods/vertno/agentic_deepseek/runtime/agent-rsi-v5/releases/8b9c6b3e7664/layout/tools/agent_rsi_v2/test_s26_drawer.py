"""Public S25 dev_051 replay of a continuation between two already measured pulls."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import test_s25_drawer as archive
from contracts import measured_pose
from providers import grasp_geometry as geo
from skills_v2 import PendingGrip, Skills, serial


HERE=Path(__file__).resolve().parent
EVIDENCE=Path(os.environ.get("S26_DRAWER_EVIDENCE",HERE.parent/"evidence"))
TRIALS=Path(os.environ.get("S26_PUBLIC_EIGHT",HERE.parents[4]/"course_cache/agent-rsi/plan-a-20261202/s25-eight-public/episodes/trials"))
DEPTH_SHA="ab85a334a42b5f460063295a96c1e9dc1cdbde6e39c4fbd2d2b6c24b97c708cd"


def recorded():
    with (patch.object(archive,"ROOT",TRIALS),patch.object(archive,"EVIDENCE",EVIDENCE),
          patch.dict(archive.RENDERS,{"dev_051":("3","s25-dev051-fixed.npz",DEPTH_SHA)})):
        return archive.PublicDrawer("dev_051")


class Continuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=recorded()

    def setUp(self):
        self.d=self.data;self.obs=self.d.obs[98]
        self.items=self.d.scene[98,"agentview"]["instances"]
        self.cabs=[o for o in self.items if geo.matches(o,"cabinet")]
        self.handles=[o for o in self.items if geo.matches(o,"drawer handle")]
        self.robot=self.d.robot[98]

    def nested(self,cabs=None,check=None,obs=None,robot=None):
        info={}
        result=geo.registered_nested_drawer(self.handles,self.cabs if cabs is None else cabs,self.d.orig,
                                            self.d.model,self.obs if obs is None else obs,
                                            self.robot if robot is None else robot,check or (lambda item:(True,True)),info)
        return result,info

    def test_seven_exact_commands_and_only_the_original_eighth_request(self):
        replay=self.d.replay_to_first_new_action(False)
        self.assertEqual(replay["recorded_commands_matched"],7)
        next_action=replay["first_new_action"]
        self.assertIsNotNone(next_action,replay["last_diagnostic"])
        self.assertEqual(next_action["step"],98)
        last,previous=[np.asarray(c["command"]) for c in self.d.commands[-2:]][::-1]
        expected=last+(last-previous)  # Last four planned outward intervals have equal length.
        np.testing.assert_allclose(next_action["command"],expected,atol=2e-7,rtol=0)
        self.assertEqual(next_action["command"][-1],1.)
        self.assertFalse(replay["settled_emitted"])
        detail=replay["last_diagnostic"]
        self.assertEqual(set(detail["equivalent_cabinet_ids"]),{"a20","a21"})
        self.assertEqual(detail["nested_shared_reference_pixels"],47)
        self.assertAlmostEqual(detail["nested_iou"],8157/11484)
        for tid in ("a20","a21"):
            candidate=detail["nested_candidates"][tid]
            self.assertAlmostEqual(candidate["extension_m"],.1328511114,places=7)
            self.assertTrue(candidate["next_endpoint_ik"])
            self.assertTrue(candidate["next_sweep_clear"])
        self.assertEqual(detail["nested_candidates"]["a14"]["top_same_ray_pixels"],0)
        self.assertFalse(self.d.native["success_1_0x"])
        self.assertFalse(self.d.native["success_1_5x"])

    def test_partial_or_nonnested_masks_and_unrelated_candidates_do_not_support_continuation(self):
        cb={obj["id"]:obj for obj in self.cabs}
        small,big=sorted((cb["a20"],cb["a21"]),key=lambda o:geo.mask(o).sum())
        smallmask,bigmask=geo.mask(small),geo.mask(big)
        far=np.argwhere(~bigmask)[0]
        disjoint=smallmask.copy();disjoint[tuple(far)]=True
        c=self.d.model.static_top;cam=self.obs["camera_extrinsics"]["agentview"];k=self.obs["camera_intrinsics"]["agentview"]
        pc=(c-cam[:3,3])@cam[:3,:3]
        u,v=np.rint(pc[0,:2]/pc[0,2]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
        missing=smallmask.copy();missing[v,u]=False
        duplicate=dict(small,id="different-id")
        unsupported=dict(small,id="missing-surface",points=[])
        for name,options in (("not nested",[dict(small,mask=disjoint),big]),("missing one shared ray",[dict(small,mask=missing),big]),
                             ("identical duplicate",[small,duplicate]),("unrelated only",[cb["a14"]]),
                             ("one supported plus unrelated",[big,cb["a14"]]),
                             ("unmeasured overlapping third mask",[small,big,unsupported]),
                             ("unmeasured grid for third mask",[small,big,dict(cb["a14"],mask=None)])):
            with self.subTest(name):
                calls=[]
                result,info=self.nested(options,lambda o:(calls.append(o) or (True,True)))
                self.assertIsNone(result,info)
                self.assertFalse(calls)
        covered=self.robot.copy();covered[v,u]=self.obs["depth"]["agentview"].squeeze()[v,u]
        self.assertIsNone(self.nested(robot=covered)[0])
        changed=deepcopy(self.obs);changed["depth"]["agentview"].squeeze()[v,u]-=.035
        self.assertIsNone(self.nested(obs=changed)[0])

    def test_every_candidate_must_independently_pass_ik_and_sweep(self):
        for denied in ((False,True),(True,False)):
            with self.subTest(denied=denied):
                calls=[]
                def check(obj):
                    calls.append(obj["source_step"])
                    return (True,True) if len(calls)==1 else denied
                result,info=self.nested(check=check)
                self.assertIsNone(result)
                self.assertEqual(calls,[98,98])
                self.assertIn("next planned pull",info["reason"])

    def test_disagreeing_anchor_handle_or_plane_cannot_be_averaged(self):
        real=geo.registered_drawer
        for changed in ("front","upper","middle","observed mask","missing independent registration"):
            with self.subTest(changed=changed):
                def change(*args,**kwargs):
                    row=real(*args,**kwargs)
                    if args[1]["id"]!="a21" or row is None:return row
                    if changed=="missing independent registration":return None
                    handles,front=deepcopy(row)
                    if changed=="front":front+=.006*self.d.model.outward
                    elif changed=="observed mask":handles[1]["mask"][:]=False
                    else:handles[2 if changed=="upper" else 1]["registered_center"][2]+=.006
                    return handles,front
                with patch.object(geo,"registered_drawer",side_effect=change):
                    self.assertIsNone(self.nested()[0])

    def test_initial_grasp_recovery_release_and_before_sustained_motion_retain_strict_registration(self):
        model=self.d.model;obs=self.obs
        scene={"step":98,"view":"agentview","instances":[dict(o,source_step=98,source_camera="agentview") for o in self.items]}
        sk=Skills(type("Snapshot",(),{"get_obs":lambda _:obs})(),{},"goal",object(),ik=self.d.ik)
        sk.drawer_template=(self.d.orig,model,"a4");sk.self_depth_cache=(98,self.robot,None,None)
        self.assertIsNone(sk._registered_drawer(scene,allow_lower_occlusion=True))
        sk.pending=PendingGrip(model.handle["id"],"middle drawer handle",measured_pose(obs),geo.center(model.handle),
                               cabinet_id="a4",drawer=model,measured_drawer_pulls=1)
        sk.grip=1
        self.assertIsNone(sk._registered_drawer(scene,allow_lower_occlusion=True,next_pull=measured_pose(obs)))
        sk.pending.measured_drawer_pulls=3
        self.assertIsNone(sk._registered_drawer(scene,allow_lower_occlusion=True))  # recovery/open/final checks use this entry.
        sk.grip=-1
        self.assertIsNone(sk._registered_drawer(scene,allow_lower_occlusion=True,next_pull=measured_pose(obs)))


def receipt():
    data=recorded()
    replay=data.replay_to_first_new_action(False)
    last=np.asarray(data.commands[-1]["command"]);previous=np.asarray(data.commands[-2]["command"])
    expected=last+(last-previous)
    np.testing.assert_allclose(replay["first_new_action"]["command"],expected,atol=2e-7,rtol=0)
    captured=data.folder/"public/s0098"
    return serial({"schema":"air5023-s26-public-drawer-continuation-v1","episode":"dev_051",
        "scope":"Replay of seven public S25 commands. Stop before executing the eighth. No policy scoring change, new episode, provider request, or simulator step.",
        "recorded_native_outcome":{k:data.native[k] for k in ("steps_taken","macro_turns","success_1_0x","success_1_5x")},
        "recorded_ordered_prefix":json.loads((data.folder/"result.json").read_bytes())["process"]["prefix_by_target"],
        "expected_final_180mm_request":expected,"replay":replay,"public_input_sha256":{
            "robot_only_depth":DEPTH_SHA,"robot_model_xml":archive.digest(EVIDENCE/"s23-panda-robot.xml"),
            "commands":archive.digest(data.folder/"commands.json"),"native_result":archive.digest(data.folder/"result.json"),
            "geometry_s0098":archive.digest(captured/"geometry.npz"),"robot_s0098":archive.digest(captured/"robot.json"),
            "agentview_s0098":archive.digest(captured/"agentview.png"),
            "agentview_model_s0098":next(archive.digest(p) for p in data.folder.glob("visual-*.json") if
                                         (r:=json.loads(p.read_bytes()))["step"]==98 and r["view"]=="agentview")},
        "source_sha256":{f:archive.digest(HERE/f) for f in ("providers/grasp_geometry.py","skills_v2.py","test_s26_drawer.py")}})


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--receipt":
        Path(sys.argv[2]).write_text(json.dumps(receipt(),allow_nan=False,indent=2)+"\n",encoding="utf-8")
    else:unittest.main()
