"""Offline regression of V5 joint grounding, safe observation and physically distinct rim options."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from bowl_v5 import BowlSkillsMixin, base, between_report, rim_contacts


def item(ident, name, x, y, score=.9):
    samples=[[x+dx,y+dy,.9+dz] for dx in (-.006,0,.006)
             for dy in (-.005,0,.005) for dz in (0,.01)]
    return dict(id=ident,label=name,categories=[name],points=samples,score=score)


def example():
    bowl=item("T","black bowl",0,0)
    for row in bowl["points"]:
        row[0]*=3;row[1]*=3
    return {"instances":[item("P","plate",-.1,0),bowl,
                         item("R","small dipping bowl",.1,0)],"labels":{}}


def ring():
    radius=np.array([.046,.048,.050])
    coords=[[r*np.cos(a),r*np.sin(a),z] for a in np.linspace(0,2*np.pi,144,endpoint=False)
            for r in radius for z in np.linspace(.040,.067,8)]
    return np.array(coords)


class Mixed(BowlSkillsMixin,base.Skills):
    pass


class EvidenceTests(unittest.TestCase):
    def rank(self,obj):
        return between_report(obj,"black bowl","plate","ramekin")

    def test_rank_resolves_multiple_plates(self):
        scene=example()
        scene["instances"].append(item("W","plate",-.1,.015,.28))
        report=self.rank(scene)
        self.assertEqual((report["target_id"],report["first_id"],report["second_id"]),("T","P","R"))
        self.assertGreater(report["margin"],.045)

    def test_competing_strong_plates_abstain(self):
        scene=example()
        scene["instances"].append(item("W","plate",-.1,.015,.9))
        report=self.rank(scene)
        self.assertEqual(report["status"],"ambiguous")
        self.assertIsNone(report["target_id"])
        self.assertEqual(len(report["candidates"]),2)

    def test_colocated_and_outside_anchors_reject(self):
        for x in (.10,.21):
            scene=example()
            scene["instances"][1]=item("T","black bowl",x,0)
            self.assertEqual(self.rank(scene)["status"],"unavailable")

    def test_occluded_real_reference_cannot_be_substituted_by_black_bowl(self):
        scene=example()
        ref=scene["instances"][2]
        ref["categories"]+=["black bowl","bowl"]
        scene["instances"][1]["categories"]+=["small dipping bowl","bowl"]
        self.assertEqual(self.rank(scene)["status"],"ambiguous")
        self.assertIsNone(self.rank(scene)["second_id"])
        proven=between_report(scene,"black bowl","plate","ramekin",corroborated=[("R","ramekin")])
        self.assertEqual(proven["second_id"],"R")
        scene["labels"]={"ramekin":{"id":"R","status":"accepted"},"plate":{"id":"P","status":"accepted"}}
        s=object.__new__(Mixed);s.names={};s.ids={}
        s._scene=lambda:scene;s._gap=Mock()
        self.assertIsNone(s.locate("ramekin"))
        s._gap.assert_called_once()

    def test_joint_commit_is_atomic(self):
        s=object.__new__(Mixed)
        s._scene=lambda:example()
        s.names={"R":"plate"}
        s._event=Mock()
        s._remember=Mock()
        self.assertEqual(s.rank_between("black bowl","plate","ramekin")["status"],"ambiguous")
        s._remember.assert_not_called()

    def test_joint_identity_provides_both_anchors_to_the_unchanged_stage_grader(self):
        from process_eval import identify, PASS
        s=object.__new__(Mixed)
        scene=example()
        other=item("B","black bowl",.14,.09,.7)
        for xyz in other["points"]:
            xyz[0]=.14+3*(xyz[0]-.14)
            xyz[1]=.09+3*(xyz[1]-.09)
        scene["instances"].append(other)
        s._scene=lambda:scene
        s.names={};s.ids={};s.expected={}
        records=[]
        s._event=lambda kind,query="",track_id=None,**kv:records.append(dict(kind=kind,query=query,track_id=track_id,**kv))
        self.assertEqual(s.rank_between("black bowl","plate","ramekin")["status"],"accepted")
        event=next(e for e in records if e["kind"]=="identity" and e["query"]=="black bowl")
        self.assertEqual(identify(base.serial(event)),PASS)
        self.assertIn("B",event["candidate_ids"])

    def test_inspect_requires_empty_hand(self):
        s=object.__new__(Mixed)
        s.grip=1
        s._event=Mock()
        s._inspection_route=Mock()
        self.assertEqual(s.inspect_instance("X","plate")["status"],"unavailable")
        s._inspection_route.assert_not_called()

    def test_ring_has_distinct_sides_and_measured_height(self):
        data=ring()
        options=rim_contacts(data,np.array([.2,0,.19]),floor=.03)
        self.assertGreaterEqual(len(options),6)
        self.assertTrue(any(a[1][:2]@b[1][:2]<-.9 for a in options for b in options))
        for position,axis,width in options:
            self.assertGreater(position[2]-.03,.020)
            self.assertTrue(np.any(np.abs(data[:,2]-position[2])<=.003))
            self.assertLessEqual(width,.022)

    def test_missing_lower_wall_does_not_invent_a_patch(self):
        data=ring()
        self.assertEqual(rim_contacts(data[data[:,2]>.066],np.zeros(3)),[])
        self.assertEqual(rim_contacts(data,np.zeros(3),floor=.066),[])

    def test_pair_of_nearby_grasps_not_advertised_as_different_sides(self):
        s=object.__new__(Mixed)
        s._v5_rim_center=np.zeros(2)
        s.api=SimpleNamespace(get_obs=lambda:{"gripper_qpos":np.zeros(2)})
        s.cal=SimpleNamespace(pad_center=lambda pose,q:pose[:3,3])
        def pose(a):
            m=np.eye(4);m[:2,3]=.045*np.array([np.cos(a),np.sin(a)]);return m
        self.assertFalse(s._distinct_grasp(pose(0),pose(.5)))
        self.assertTrue(s._distinct_grasp(pose(0),pose(2.9)))

    def test_closure_and_object_motion_are_independently_required(self):
        s=object.__new__(Mixed)
        s.api=SimpleNamespace(get_obs=lambda:{"gripper_qpos":np.array([.0013,-.0013])})
        pose=np.eye(4);pose[2,3]=.02
        lift=dict(same_id=True,wrist_between=False,eef_after_xyz=[0,0,.02],eef_before_xyz=[0,0,0],
                  object_after_xyz=[0,0,.002],object_before_xyz=[0,0,0])
        s._v5_rim_grip={"track_id":"T","lift":lift,"grip_observation":{"opening_m":.021}}
        self.assertTrue(s._empty_rim_after_lift("T",pose))
        lift["object_after_xyz"]=[0,0,.018]
        self.assertFalse(s._empty_rim_after_lift("T",pose))
        lift.update(object_after_xyz=[0,0,.002],wrist_between=None)
        self.assertFalse(s._empty_rim_after_lift("T",pose))

    def test_checked_empty_recovery_and_support_negative(self):
        for support_ok,wrist_ok,expect_open in ((True,True,True),(False,True,False),(True,False,False)):
            with self.subTest(support=support_ok,wrist=wrist_ok):
                s=object.__new__(Mixed)
                floor=.90
                obj=item("T","black bowl",0,0)
                xyz=base.position(obj)
                contact=np.eye(4);contact[2,3]=.94
                raised=contact.copy();raised[2,3]+=.018
                obs={"step":12,"gripper_qpos":np.array([.0013,-.0013]),"eef_pos":raised[:3,3]}
                s.api=SimpleNamespace(get_obs=lambda:obs)
                s.cal=base.GripperCalibration()
                s.names={"T":"black bowl"};s.held=None;s.release_pending=None;s.grip=1;s.expected={}
                s.pending=SimpleNamespace(track_id="T",query="black bowl",source_xyz=xyz,
                                          contact_pose=contact,support_z=floor)
                s._available=lambda:True
                s._recover_pending=Mock(return_value=False)
                s._track=Mock(return_value=obj)
                s._event=Mock()
                s._clear_to_open_in_place=Mock(return_value=True)
                s._move=Mock(return_value=False)
                s._v5_rim_grip={"track_id":"T","grip_observation":{"opening_m":.021},
                    "lift":dict(same_id=True,wrist_between=False,eef_before_xyz=contact[:3,3],eef_after_xyz=raised[:3,3],
                                object_before_xyz=xyz,object_after_xyz=xyz)}
                def open_once(_):
                    obs["gripper_qpos"]=np.array([.039,-.039])
                    return True
                s._jaw=Mock(side_effect=open_once)
                volume=np.array([False]) if wrist_ok else None
                with patch.object(base,"rgbd_cloud",return_value=[]), patch.object(base,"table_height",return_value=floor if support_ok else None), \
                     patch.object(base,"wrist_pad_observation",return_value=(volume,{})), patch.object(base,"measured_pose",return_value=raised), \
                     patch.object(base,"residual",return_value=(.018,0.)):
                    self.assertEqual(s.recover_grasp("T"),expect_open)
                self.assertEqual(s._jaw.call_count,int(expect_open))
                self.assertEqual(s.pending is None,expect_open)

    def test_transport_and_contact_retain_frozen_safety_checks(self):
        self.assertIs(Mixed._approach_selection,base.Skills._approach_selection)
        self.assertIs(Mixed._verify_pick,base.Skills._verify_pick)
        self.assertIs(Mixed._move,base.Skills._move)
        self.assertEqual(base.POS_TOL,.012)


if __name__=="__main__":
    unittest.main()
