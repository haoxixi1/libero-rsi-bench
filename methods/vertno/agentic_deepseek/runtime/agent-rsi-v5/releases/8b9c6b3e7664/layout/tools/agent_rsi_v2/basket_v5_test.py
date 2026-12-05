"""Regression cases for public basket registration, rejection and footprint accounting."""
import unittest

import numpy as np

from basket_v5 import BasketSkillsMixin, depth_grid, pair_sites, register_basin, support_model, survey_advice


def scene():
    axis=np.linspace(-.105,.105,141)
    x,y=np.meshgrid(axis,axis)
    distance=np.maximum(abs(x),abs(y))
    z=np.where(distance>.085,-.01,np.minimum(.085,np.maximum(0.,(distance-.056)*3.3)))
    xyz=np.stack((x,y,z),axis=2)
    wall=(distance>.056)&(distance<.084)
    fixed=xyz[wall&(x<.022)][::2]
    return xyz,fixed


class BasketRegistrationTest(unittest.TestCase):
    def test_live_json_calibration_matches_numpy_capture(self):
        import json
        depth = np.array([[.3, .6, 0], [.45, .5, .8]])
        intrinsics = np.array([[224., 0., 1.], [0., 224., 1.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3, 3] = [.2, -.15, .7]
        public = json.loads(json.dumps([depth.tolist(), intrinsics.tolist(), pose.tolist()]))
        np.testing.assert_allclose(depth_grid(*public), depth_grid(depth, intrinsics, pose))

    def test_partial_wrist_ring(self):
        xyz,fixed=scene()
        xyz[(xyz[:,:,0]>.065)&(abs(xyz[:,:,1])<.018)]=np.nan
        found,why=register_basin(xyz,fixed)
        self.assertIsNotNone(found,why)
        self.assertGreater(found.rim[2]-found.floor_z,.06)

    def test_disagreeing_positions(self):
        xyz,fixed=scene()
        self.assertIsNone(register_basin(xyz,fixed+[.08,.04,0])[0])

    def test_no_wrist_floor(self):
        xyz,fixed=scene()
        xyz[xyz[:,:,2]<.02]=np.nan
        self.assertIsNone(register_basin(xyz,fixed)[0])

    def test_solid_surface(self):
        xyz,fixed=scene()
        xyz[:,:,2]=.082
        self.assertIsNone(register_basin(xyz,fixed)[0])

    def test_raised_hoop_over_table(self):
        xyz,fixed=scene()
        xyz[:,:,2]=np.where(xyz[:,:,2]>.070,.082,0.)
        self.assertIsNone(register_basin(xyz,fixed)[0])

    def test_complementary_walls(self):
        xyz,_=scene()
        # The fixed camera sees another face 12–14 mm outside the surveyed
        # inner lip. No fixed point lies within the exact 8-mm matching radius.
        ys,zs=np.meshgrid(np.linspace(-.071,.071,41),np.linspace(.015,.085,21))
        fixed=np.stack((np.full_like(ys,-.097),ys,zs),axis=2).reshape(-1,3)
        found,why=register_basin(xyz,fixed)
        self.assertIsNotNone(found,why)
        self.assertEqual(found.agreement,0)

    def test_fusion_replaces_repeat_view_and_preserves_obstacles(self):
        xyz,fixed=scene();found,why=register_basin(xyz,fixed)
        self.assertIsNotNone(found,why)
        skills=BasketSkillsMixin(); eye=np.array([0.,0.,.35]);world=xyz.reshape(-1,3)
        left=found.lining[found.lining[:,0]<=.002];right=found.lining[found.lining[:,0]>=-.002]
        v1=(eye,world,left); v2=(eye+[.025,0.,0.],world,right)
        skills._remember_basin('t','a',found,v1);skills._remember_basin('t','a',found,v1)
        self.assertEqual(len(skills._v5_baskets['t'][2]),1)
        skills._remember_basin('t','a',found,v2)
        views=skills._v5_baskets['t'][2]; self.assertEqual(len(views),2)
        merged=support_model(found,views); one=support_model(found,[v1])
        self.assertGreater(np.ptp(merged.floor_xy[:,0]),1.5*np.ptp(one.floor_xy[:,0]))
        block=np.array([[0.,0.,.11]])
        obstructed=support_model(found,[v1,(v2[0],np.vstack((v2[1],block)),v2[2])],.02)
        self.assertFalse(obstructed.supports(np.zeros(2),.02))
        advice=survey_advice(found,[v1],{'center','left'})
        self.assertEqual(advice['next_survey_side'],'right')
        skills._remember_basin('t','different',found,v1)
        self.assertEqual(len(skills._v5_baskets['t'][2]),1)

    def test_single_paired_and_occupied_sites(self):
        xyz,fixed=scene(); found,why=register_basin(xyz,fixed)
        self.assertIsNotNone(found,why)
        eye=np.array([0.,0.,.35]);view=eye,xyz.reshape(-1,3),found.lining
        box=support_model(found,[view],.020)
        small,_=box.candidate_sites(.020)
        pair=pair_sites(small,small,.046)
        self.assertIsNotNone(pair)
        available,counts=box.candidate_sites(.020,[(pair[0],.020)])
        self.assertTrue(available);self.assertGreater(counts['occupied'],0)
        box=support_model(found,[view],.040)
        large,_=box.candidate_sites(.040)
        self.assertTrue(large);self.assertIsNone(pair_sites(large,large,.086))


if __name__=='__main__':
    unittest.main()
