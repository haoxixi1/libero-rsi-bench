"""Test the archived carry and placement decisions with real geometry, plus nearby obstacles."""
import json,os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial import cKDTree
from contracts import GripperCalibration
from providers.attached_edge import retained_obstacles
from providers.can_placement import AttachedCan,release_alignment
from providers.grasp_geometry import Container
from providers.grasp_geometry import path_clear,through_opening,mask
from providers.local_support import local_basket
from option_a_qualification import ROSTER,TASKS,result_pass
from skills_v2 import Skills,position


REPLAY=Path(os.environ.get('V3_REPLAY',str(Path(__file__).resolve().parents[2]/'course_cache/agent-rsi/v3-20261202/replay')))


class CarryGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=np.load(REPLAY/'option-a-carry.npz');f=cls.f
        cls.instances=json.loads((REPLAY/'option-a-masks.json').read_bytes());cls.target=next(v for v in cls.instances if v['id']=='a2')
        cls.obs={k:{'agentview':f[k+'_agentview']} for k in ('depth','camera_intrinsics','camera_extrinsics')}
        cls.prior=dict(depth=f['prior'],camera=f['camera_extrinsics_agentview'],intrinsics=f['camera_intrinsics_agentview'])
        cls.p0=f['p0'];cls.p1=f['p1'];cls.cloud=f['cloud'];cls.cal=GripperCalibration();cls.w=float(f['opening'])
        center=position(cls.target);cls.center=center
        cls.payload=AttachedCan(center-cls.p0[:3,3],float(f['radius']),float(f['below']),float(f['above']),cls.p0[:3,:3])
        cls.scope=(center,float(f['radius']),cls.p0[2,3]-f['below'],cls.p0[2,3]+f['above'])
        cls.guard=f['guard']

    def keep(self,x,others=None,prior=None,guard=None):
        return retained_obstacles(x,self.obs,self.target,self.instances if others is None else others,*self.scope,
                                  self.prior if prior is None else prior,self.guard if guard is None else guard)

    def test_frozen_carry_removes_only_two_returns_and_sweeps_clear(self):
        k=self.keep(self.cloud);self.assertEqual(np.count_nonzero(~k),2)
        self.assertFalse(path_clear(self.p0,self.p1,self.cloud,self.cal,self.w,payload=self.payload,protected=self.guard))
        self.assertTrue(path_clear(self.p0,self.p1,self.cloud[k],self.cal,self.w,payload=self.payload,protected=self.guard))

    def test_supported_wire_known_object_protected_and_static_surface_survive(self):
        pt=self.cloud[~self.keep(self.cloud)][0];idx=np.linalg.norm(self.cloud-pt,axis=1).argmin()
        with_wire=np.vstack((self.cloud,pt+[.003,.002,0]));self.assertTrue(self.keep(with_wire)[idx])
        u,v=self.project(pt);extra=np.zeros(mask(self.target).shape,bool);extra[v,u]=True
        self.assertTrue(self.keep(self.cloud,self.instances+[dict(id='unrelated',mask=extra)])[idx])
        self.assertTrue(self.keep(self.cloud,guard=pt[None,:])[idx])
        static=dict(self.prior,depth=self.obs['depth']['agentview'].squeeze());self.assertTrue(self.keep(self.cloud,prior=static)[idx])

    def project(self,p):
        t=self.f['camera_extrinsics_agentview'];k=self.f['camera_intrinsics_agentview'];cp=(p-t[:3,3])@t[:3,:3];uv=k@cp
        return np.rint(uv[:2]/uv[2]).astype(int)

    def test_supported_release_yaw_and_full_opening_above_observed_liner(self):
        f=np.load(REPLAY/'option1-can.npz');radius=self.payload[1];rim=tuple(f[k] for k in ('rim_hull','rim_planes','rim_z'))
        base=Container(rim[0],rim[1],float(f['support_z']),float(rim[2]),f['floor_equations'],f['selected_floor_xy'],True,f['obstructions_xy'])
        views=[tuple(f[k+str(i)] for k in ('eye_','world_','material_')) for i in (0,1)]
        box=local_basket(base,views,rim,radius,through_opening);sites=[v[0] for v in box.candidate_sites(radius)[0]];best=box.spot(radius)
        lower=(.06497965095979666,float(self.f['below']));cloud=np.vstack((self.cloud[self.keep(self.cloud)],self.guard))
        hit=release_alignment(box,best,sites,self.p0,self.p1[2,3],self.payload,self.cal,self.w,cloud,.016,lower,lambda p:True)
        self.assertIsNotNone(hit);site,over,gap,angle=hit
        self.assertNotEqual(angle,0);self.assertTrue(box.supports(site,radius))
        self.assertLessEqual(gap+.5*np.ptp(lower)+np.ptp(box.support_interval(site)),.04)
        self.assertTrue(np.allclose(site,over[:2,3]+self.payload.offset_at(over[:3,:3])[:2]))
        # A solid obstacle across the receiving opening invalidates every final pose.
        xs=np.arange(-.04,.065,.004);ys=np.arange(.195,.311,.004);xx,yy=np.meshgrid(xs,ys)
        shelf=np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,.080)))
        self.assertIsNone(release_alignment(box,best,[site],self.p0,self.p1[2,3],self.payload,self.cal,self.w,
                                             np.vstack((cloud,shelf)),.016,lower,lambda p:True))

    def test_gripper_dwell_measures_actual_opening_and_reserves_retreat(self):
        from unittest.mock import patch
        class Plant:
            def __init__(self):
                self.width=.061;self.turns=8;self.max_turns=15;self.grip=-1
                self.obs=dict(step=30,eef_quat=[0,0,0,1],eef_pos=[0,0,0]);self.api=self
            def _available(self):return True
            def _track(self,tid):return dict(id=tid)
            def _opening_clear(self,*a,**k):return True
            def move_to(self,*a,**k):self.width=.073;self.obs['step']+=1
        plant=Plant()
        with patch('skills_v2.opening',lambda obs:plant.width):
            self.assertTrue(Skills._await_payload_open(plant,.053,np.eye(4),'t','basket',[]))
            self.assertEqual(plant.turns,9)
            plant.width=.053;self.assertFalse(Skills._await_payload_open(plant,.053,np.eye(4),'t','basket',[]))


class NewGate(unittest.TestCase):
    def test_two_official_cans_and_drawer_required_bowl_is_observed(self):
        rows=[]
        for i,(eid,t) in enumerate(zip(ROSTER,TASKS)):
            rows.append(dict(eid=eid,task=t,status='scored',policy_error=None,official=dict(episode_id=eid,split='dev',task_key=t+'_t0',
                             macro_turns=11,success_1_0x=i<3,success_1_5x=i<3),process=dict(issues=[],provider_errors=[],prefix_by_target={'target':4})))
        self.assertTrue(result_pass(rows))
        rows[1]['official']['success_1_0x']=False;self.assertFalse(result_pass(rows))
        rows[1]['official']['success_1_0x']=True;rows[2]['official']['success_1_0x']=False;self.assertFalse(result_pass(rows))
