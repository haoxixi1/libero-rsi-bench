"""Small regression cases for the four public-image repairs."""
import json
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from providers.grasp_geometry import drawer_geometry
from providers.identity import IdentityReplyError, LlamaReader, gravity_ccw, single_package_images
from scipy.spatial.transform import Rotation
from providers.vision import ramekin_reference
from test_skills_v2 import cabinet_scene


class VisualRepairTests(unittest.TestCase):
    def test_schema_forces_count_and_records_invalid_numbers_and_truncation(self):
        reader = LlamaReader(port=1)
        pic = Image.new("RGB", (32,32))
        def answer(number, reason):
            data = {"items":[{"number":number,"product":"unknown","visible_words":"","graphic":""}]}
            return {"choices":[{"message":{"content":json.dumps(data)},"finish_reason":reason}],"usage":{}}
        reader.exchange = Mock(return_value=answer(1,"stop"))
        reader.identify([pic,pic],candidate_count=1)
        schema = reader.exchange.call_args.args[2]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["items"]["maxItems"],1)
        self.assertTrue(reader.last_usage["format_valid"])
        for number, reason in ((1,"length"),(2,"stop"),(True,"stop")):
            reader.exchange.return_value=answer(number,reason)
            with self.assertRaises(IdentityReplyError):
                reader.identify([pic,pic],candidate_count=1)
            self.assertFalse(reader.last_usage["format_valid"])

    def test_closeup_keeps_original_orientation_edge_context_and_ocr_mask(self):
        rgb = np.zeros((20,32,3),dtype="uint8")
        rgb[:,:,0] = np.arange(32,dtype="uint8")
        rgb[4:14,:5,1] = 231
        mask = np.zeros(rgb.shape[:2],bool)
        mask[4:14,:5] = True
        pictures,crops = single_package_images(rgb,{"bbox":(0,4,5,14),"mask":mask})
        np.testing.assert_array_equal(np.asarray(pictures[0]),rgb[:,::-1])
        np.testing.assert_array_equal(np.asarray(crops[0]),rgb[4:14,:5][:,::-1])
        zoom = np.asarray(pictures[1])
        self.assertEqual(max(pictures[1].size),384)
        self.assertGreater(zoom[zoom.shape[0]//2,-1,1],220)
        self.assertLess(zoom[0,0,1],20)

    def test_neighbor_is_suppressed_in_crop_but_context_and_target_remain_visible(self):
        rgb=np.full((36,42,3),55,dtype=np.uint8)
        own=np.zeros((36,42),bool); own[8:29,12:29]=True;own[17:,20:]=False
        other=np.zeros_like(own);other[17:31,20:30]=True
        rgb[own]=[0,170,0];rgb[other]=[244,6,0]
        for angle in (0.,83.2):
            pictures,crops=single_package_images(rgb,{"bbox":[12,8,29,29],"mask":own},
                                                  package_mask=own|other,angle=angle)
            np.testing.assert_array_equal(pictures[0],rgb[:,::-1])
            for crop in (np.asarray(pictures[1]),np.asarray(crops[0])):
                self.assertFalse(((crop[:,:,0]>180)&(crop[:,:,1]<32)).any())
                self.assertTrue(((crop[:,:,1]>150)&(crop[:,:,0]<32)).any())

    def test_wrist_gravity_uses_observed_xyzw_pose_and_degenerate_views_stay_unrotated(self):
        self.assertAlmostEqual(gravity_ccw(Rotation.from_euler("x",60,degrees=True).as_quat()),90.)
        self.assertEqual(gravity_ccw([0,0,0,1]),0.)
        self.assertEqual(gravity_ccw(None),0.)
        with self.assertRaises(ValueError):gravity_ccw([0.,0.,0.,0.])

    def test_size_rejects_ties_and_ignores_plate_detected_as_bowl(self):
        def bowl(key, start, r, categories):
            m=np.zeros((20,48),bool)
            m[2:8,start:start+8]=True
            angles=np.linspace(0,2*np.pi,150,endpoint=False)
            points=np.column_stack((r*np.cos(angles),r*np.sin(angles),np.ones_like(angles)))
            return {"id":key,"categories":categories,"mask":m,"points":points}
        plate=bowl("dish",2,.07,["plate"])
        duplicate=bowl("dish-2",2,.07,["bowl","small ceramic bowl"])
        big=bowl("x",14,.05,["black bowl","bowl","small ceramic bowl"])
        small=bowl("y",27,.03,["black bowl","bowl","small ceramic bowl"])
        ref, proof=ramekin_reference([small,duplicate,plate,big])
        self.assertEqual(ref["id"],"y")
        self.assertEqual(proof["shared_plate_footprints"],["dish-2"])
        small["points"]=big["points"].copy()
        self.assertIsNone(ramekin_reference([small,duplicate,plate,big])[0])

    def test_drawer_requires_unique_supported_triplet_and_unique_middle(self):
        handles,cabinet=cabinet_scene()
        fragment=dict(handles[2],id="fragment",points=handles[2]["points"][:7])
        self.assertEqual(drawer_geometry([fragment,*handles],cabinet).handle["id"],handles[1]["id"])
        full_top=dict(handles[2],id="other-top")
        self.assertIsNone(drawer_geometry([full_top,*handles],cabinet))
        another_middle=dict(handles[1],id="other-middle")
        self.assertIsNone(drawer_geometry([another_middle,*handles],cabinet))


if __name__=="__main__":
    unittest.main()
