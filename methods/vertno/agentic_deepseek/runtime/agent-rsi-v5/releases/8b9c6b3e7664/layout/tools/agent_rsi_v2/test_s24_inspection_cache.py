"""A new camera hint must preserve the exact same-frame observation cache key."""
import unittest
from types import SimpleNamespace

import numpy as np

from skills_v2 import Skills
from test_skills_v2 import FabricatedRobot, IKFixture, VisionFixture


class InspectionMemo(unittest.TestCase):
    def test_hint_invalidation_does_not_request_the_same_frame_twice(self):
        robot=FabricatedRobot()
        visual=VisionFixture(robot)
        calls=[]
        def analyze(*args,**kwargs):
            calls.append(1)
            return visual.analyze(*args,**kwargs)
        sk=Skills(robot,{},"long",SimpleNamespace(analyze=analyze),ik=IKFixture())
        sk.reading_poses[("absent","tomato sauce")]={"center":np.zeros(3)}
        queries=("can","carton")
        one=sk._scene(queries=queries)
        two=sk._scene(queries=queries)
        self.assertIs(one,two)
        self.assertEqual(calls,[1])
        self.assertFalse(sk.reading_poses)
