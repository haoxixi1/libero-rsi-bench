"""Real RGB-D replay and near-miss controls for the supplementary engineering qualification."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from contracts import GripperCalibration
from providers.bowl_profile import BowlProbe,probe_payload
from providers.grasp_geometry import Container,measured_basket,path_clear,through_opening
from providers.local_support import LocalBasket
from qualification_v3 import PARENT,ROSTER,TASKS,supplementary_pass


REPLAY=Path(os.environ.get("V3_REPLAY",str(Path(__file__).resolve().parents[2]/"course_cache/agent-rsi/v3-20261202/replay")))


class MeasuredLiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=np.load(REPLAY/"option1-can.npz")
        cls.r=.0353789952697252
        cls.rim=tuple(f[k] for k in ("rim_hull","rim_planes","rim_z"))
        cls.views=[tuple(f[k+str(i)] for k in ("eye_","world_","material_")) for i in (0,1)]
        cls.basket={"points":f["fixed_surface"]}
        cls.base=Container(f["rim_hull"],f["rim_planes"],float(f["support_z"]),float(f["rim_z"]),
                           f["floor_equations"],f["selected_floor_xy"],True,f["obstructions_xy"])
        cls.model=measured_basket(cls.basket,cls.views,rim_override=cls.rim,footprint=cls.r)
        cls.site=cls.model.spot(cls.r)
        cls.raw=np.vstack([w[through_opening(w,eye,cls.rim)] for eye,w,own in cls.views])
        cls.anchors=f["floor_measured_xyz"]

    def test_corrected_actual_container_height_and_support(self):
        self.assertIsNone(self.base.spot(self.r))
        self.assertIsInstance(self.model,LocalBasket);self.assertIsNotNone(self.site)
        top,low,margin,tilt=self.model.measurement(self.site)
        self.assertLessEqual(top-low,.012);self.assertGreater(top,self.base.support_z+.005)
        self.assertGreater(margin,.006);self.assertLess(tilt,.159)
        self.assertEqual(self.model.support_interval(self.site),(low,top))
        self.assertTrue(self.model.supports(self.site,self.r))

    def test_unseen_hole_high_obstacle_and_unknown_support(self):
        delta=np.linalg.norm(self.raw[:,:2]-self.site,axis=1)
        hole=LocalBasket(self.base,self.raw[delta>.013],self.anchors,self.r)
        self.assertIsNone(hole.measurement(self.site))
        extra=np.r_[self.site,self.base.support_z+.045][None,:]
        for bad in (np.vstack((self.raw,extra)),self.raw+np.array([0,0,.034])):
            self.assertIsNone(LocalBasket(self.base,bad,self.anchors,self.r).measurement(self.site))

    def test_edge_occupied_slot_and_narrow_ridge(self):
        self.assertFalse(self.model.supports(self.rim[0][0],self.r))
        self.assertIsNone(self.model.spot(self.r,[(self.site,self.r)]))
        dense=self.site+np.mgrid[-.05:.051:.002,-.05:.051:.002].reshape(2,-1).T
        z=np.full(len(dense),self.base.support_z);z[abs(dense[:,0]-self.site[0])<.003]+=.007
        ridge=np.column_stack((dense,z))
        self.assertIsNone(LocalBasket(self.base,ridge,ridge,self.r).measurement(self.site))

    def test_single_view_keeps_original_floor_check(self):
        box=measured_basket(self.basket,self.views[:1],rim_override=self.rim,footprint=self.r)
        self.assertNotIsInstance(box,LocalBasket);self.assertIsNone(box.spot(self.r))


class MeasuredBowl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=np.load(REPLAY/"option1-bowl.npz")
        cls.p0,cls.p1=f["p0"],f["p1"];cls.obs=f["obstacles"];cls.gap=float(f["opening"])
        cls.original=(f["offset"],float(f["radius"]),float(f["below"]),float(f["above"]))
        cls.views=[dict(surface=f[f"surface_{i}"],id="target",step=int(f[f"step_{i}"])) for i in (1,2,3)]
        cls.payload=probe_payload(cls.original,cls.p0,cls.views,"target");cls.cal=GripperCalibration()

    def sweep(self,payload,goal,added=None):
        return path_clear(self.p0,goal,self.obs,self.cal,self.gap,payload=payload,protected=added)

    def test_archived_four_collisions_clear_only_the_tapered_body(self):
        self.assertIsInstance(self.payload,BowlProbe)
        self.assertFalse(self.sweep(self.original,self.p1));self.assertTrue(self.sweep(self.payload,self.p1))

    def test_real_nearby_obstacle_and_unknown_view_remain_blocking(self):
        z=self.p0[2,3]-.033
        obstacle=np.r_[self.payload.center+[.018,.01],z][None,:]
        self.assertFalse(self.sweep(self.payload,self.p1,obstacle))
        for views in (self.views[:1],[self.views[0],self.views[0]],[dict(x,id="other") for x in self.views]):
            model=probe_payload(self.original,self.p0,views,"target");self.assertIs(model,self.original)
            self.assertFalse(self.sweep(model,self.p1))

    def test_sideways_motion_and_unobserved_height_fall_back(self):
        diag=self.p1.copy();diag[1,3]+=.008
        self.assertFalse(self.sweep(self.payload,diag))
        # Unknown height is not pruned from the broad envelope.
        p=np.array([[*self.payload.center,self.payload.heights[0]-.02]])
        self.assertTrue(self.payload.occupied(p,self.p0,self.p0,self.p1,np.ones(1,bool))[0])


class QualificationReceipts(unittest.TestCase):
    def test_source_and_all_six_results_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dest=root/"option1";dest.mkdir();key="c"*64
            def put(name,obj):
                p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))
            put("preregistration.json",dict(parent=PARENT,roster=ROSTER,limit=6,original_reservations=16,formal_calls=0))
            put("verification-release.json",dict(release_sha=key))
            db=sqlite3.connect(dest/"reservations.sqlite")
            db.execute("create table trials(mode,slot,eid,release,status)");rows=[]
            for phase,eids in ROSTER.items():
                for i,eid in enumerate(eids,1):
                    rel=PARENT if phase=="diagnose" else key;win=phase=="verify" and eid!="dev_011"
                    db.execute("insert into trials values(?,?,?,?,?)",(phase,i,eid,rel,"scored"))
                    stages={"black bowl":4} if eid=="dev_011" else {"item":1}
                    official=dict(episode_id=eid,split="dev",task_key=TASKS[eid]+"_t0",success_1_0x=win,success_1_5x=win)
                    data=dict(eid=eid,release=rel,status="scored",policy_error=None,task=TASKS[eid],official=official,
                              process=dict(issues=[],provider_errors=[],prefix_by_target=stages))
                    put(f"{phase}/{i:02d}-{eid}/result.json",data)
                    if phase=="verify":rows.append(dict(eid=eid,standard=win,extended=win,stages=stages,issues=[]))
            db.commit();db.close()
            summary=dict(release_sha=key,passed=True,supplementary_reservations=6,rows=rows);put("verify/summary.json",summary)
            self.assertTrue(supplementary_pass(root,key));self.assertFalse(supplementary_pass(root,PARENT))
            path=dest/"verify/02-dev_028/result.json";rec=json.loads(path.read_bytes());rec["official"]["success_1_0x"]=False
            put("verify/02-dev_028/result.json",rec);self.assertFalse(supplementary_pass(root,key))
