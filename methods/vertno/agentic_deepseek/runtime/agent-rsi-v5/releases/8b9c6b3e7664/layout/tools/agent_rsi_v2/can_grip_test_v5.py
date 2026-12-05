import unittest
from copy import deepcopy
import numpy as np
from can_grip_v5 import at_can_surface, followed, probe_ready

def surface():
    angle=np.linspace(-1.2,1.2,20)
    return np.array([[.03*np.cos(a),.03*np.sin(a),z] for a in angle for z in np.linspace(.001,.079,8)])

def proof():
    a=surface();delta=np.array([0.,0.,.029]);center=np.mean(np.quantile(a,[.03,.97],axis=0),axis=0)
    return dict(evidence_mode='occluded_can_follow',step=60,query='tomato sauce',track_id='p',same_id=True,
                can_follow=dict(source_id='p',raised_id='p',source_step=51,source_camera='agentview',
                                open={'joints':[.040,-.040],'count':100,'confirmed':True},closed_joints=[.031,-.031],
                                diameter=.061,expected=.060,pose_error=.005,angle=.015,gap_pixels=0,
                                before_xyz=a.tolist(),after_xyz=(a+delta).tolist()),
                closed_wrist=None,wrist_between=None,eef_before_xyz=[0.,0.,.070],eef_after_xyz=[0.,0.,.099],
                object_before_xyz=center.tolist(),object_after_xyz=(center+delta).tolist(),opening_m=.062,table_z_m=0.)

class CanGripTests(unittest.TestCase):
    def test_open_gap_evidence_needs_independent_unique_surface(self):
        p=surface();src=dict(id='a',points=p);far=dict(id='b',points=p+[.12,0,0])
        self.assertTrue(at_can_surface(p,src,[src,far])[0])
        self.assertFalse(at_can_surface(p,far,[src,far])[0])
        near=dict(id='c',points=p+[.001,0,0])
        self.assertFalse(at_can_surface(p,src,[near])[0])
        self.assertFalse(at_can_surface(np.empty((0,3)),src,[])[0])
        self.assertFalse(at_can_surface(p+[0,0,-.09],src,[])[0])

    def test_no_lift_for_empty_jaws_or_one_sided_motion(self):
        pre=proof()['can_follow']['open']
        self.assertTrue(probe_ready(pre,[.031,-.031],.061,.061,.006,.02,True))
        for q in ([.001,-.001],[.040,-.022],[.035,-.035]):
            self.assertFalse(probe_ready(pre,q,.061,.061,.006,.02,True))
        self.assertFalse(probe_ready(pre,[.031,-.031],.061,.061,.015,.02,True))
        self.assertFalse(probe_ready(dict(pre,confirmed=False),[.031,-.031],.061,.061,.006,.02,True))
        self.assertFalse(probe_ready(pre,[.031,-.031],.061,.061,.006,.02,False))

    def test_scoring_rederives_matching_lift_from_measured_surfaces(self):
        import process_eval
        e=proof();band=followed(e)
        self.assertIsNotNone(band)
        self.assertEqual(process_eval.lift(dict(e,below_interval_m=band,contact_verified=True)),process_eval.PASS)
        self.assertNotEqual(process_eval.lift(dict(e,below_interval_m=[0.,.05],contact_verified=True)),process_eval.PASS)

    def test_stationary_or_wrong_can_and_falling_payload_do_not_count(self):
        e=proof()
        for change in (dict(raised_id='other'),dict(gap_pixels=4),dict(after_xyz=e['can_follow']['before_xyz'])):
            other=deepcopy(e);other['can_follow'].update(change);self.assertIsNone(followed(other))
        for change in (dict(wrist_between=False),dict(opening_m=.004),dict(same_id=False)):
            self.assertIsNone(followed(dict(e,**change)))

    def test_rising_hand_alone_and_different_surface_are_rejected(self):
        e=proof()
        self.assertIsNone(followed(dict(e,object_after_xyz=e['object_before_xyz'])))
        e['can_follow']['after_xyz']=(np.array(e['can_follow']['after_xyz'])+[.035,0,0]).tolist()
        self.assertIsNone(followed(e))
