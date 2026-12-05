"""Regression for occluded support and staged open-gripper transfers."""
import unittest
from types import SimpleNamespace
import numpy as np
from plate_v5 import plate_reference, registered_plate
from transit_v5 import clearance_height,hover_poses
from providers import grasp_geometry as geom

class StaticPlate(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((101,101));r=np.hypot(x-50,y-50)
        z=np.where(r<36,.50+.005*(r/36)**4,.58)
        self.k=np.array([[210.,0,50.],[0,210.,50.],[0,0,1.]])
        g=np.stack(((x-50)*z/210,(y-50)*z/210,z),axis=-1)
        self.source={'id':'plate','points':g[r<36],'mask':r<36}
        self.o={'step':0,'camera_intrinsics':{'agentview':self.k.tolist()},'camera_extrinsics':{'agentview':np.eye(4).tolist()},
                'depth':{'agentview':z.copy()}}
        self.ref=plate_reference(self.o,self.source,geom)
        hidden=(x<49)&(y<49)&(r<36)
        self.live=dict(self.source,points=g[(r<36)&~hidden])
        self.o['depth']['agentview'][hidden]=.43
        self.o['step']=1
    def test_occlusion_preserves_shape_and_vacancy_invalidates_it(self):
        # Leave portions of the source outline visible in each quadrant.
        z=self.o['depth']['agentview'];z[40:48,40:48]=.50
        # Restore a measured arc of the rim in the partly covered quadrant.
        yy,xx=np.indices(z.shape);r=np.hypot(xx-50,yy-50)
        arc=(r>30)&(r<36)&(yy<49)&(xx<49)
        z[arc]=.50+.005*(r[arc]/36)**4
        result,why=registered_plate(self.ref,self.o,self.live,geom)
        self.assertIs(result,self.ref['box'],why)
        self.assertGreater(why['nearer'],0)
        z[50,72]+=.02
        self.assertIsNone(registered_plate(self.ref,self.o,self.live,geom)[0])
    def test_wrong_identity_and_hidden_whole_surface(self):
        self.assertIsNone(registered_plate(self.ref,self.o,dict(self.live,id='second plate'),geom)[0])
        self.o['depth']['agentview'][:]=.41
        self.assertIsNone(registered_plate(self.ref,self.o,self.live,geom)[0])

class StagedTransit(unittest.TestCase):
    def test_symmetric_hover_poses_preserve_height_and_target(self):
        hand=np.eye(4)
        poses=hover_poses(hand,hand,[.14,.12],.62)
        self.assertGreaterEqual(len(poses),4)
        for pose in poses:
            np.testing.assert_allclose(pose[:3,3],[.14,.12,.62])
            np.testing.assert_allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3))
            self.assertAlmostEqual(np.linalg.det(pose[:3,:3]),1.)

    def test_clearance_over_measured_obstacle_and_no_xy_transfer(self):
        start=np.eye(4);start[:3,3]=[0.,0.,.51]
        target={'points':np.array([[x,y,z] for x in (.12,.13,.14) for y in (-.025,.025) for z in (.45,.50)])}
        world=np.array([[.045,-.01,.55],[.075,.01,.57],[.05,.90,1.8]])
        level=clearance_height(start,target,world,.055)
        self.assertGreaterEqual(level,.57+.106+.0179)
        self.assertLess(level,.80)
        start[:2,3]=[.13,0.]
        self.assertIsNone(clearance_height(start,target,world,.055))

if __name__=='__main__':unittest.main()
