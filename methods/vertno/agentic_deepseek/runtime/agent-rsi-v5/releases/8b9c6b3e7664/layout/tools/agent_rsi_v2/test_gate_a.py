"""Regression checks for misleading positives, wrong drawer direction, leakage and abstention."""
import copy
import unittest

from gate_a_frames import TASKS, canonical, digest, drawer_reference, freeze_split
from gate_a_score import grade_case, score


def corpus():
    rows = [{"id": f"dev_{i:03d}", "task": list(TASKS)[i // 25]} for i in range(100)]
    freeze_split(rows)
    index = {"cases": rows}
    checksum = digest(canonical(index))
    pred = {"schema": "air5023-start-predictions-v2", "complete": True, "split": "audit",
            "frame_index_sha256": checksum, "backend": "mm-grounding-dino+sam2.1",
            "provider_fingerprint": "mock-contract", "cases": {}}
    labels = {"schema": "air5023-independent-labels-v2", "blind_source": "human_public_frames",
              "split": "audit", "frame_index_sha256": checksum, "cases": {}}
    for row in rows:
        if row["split"] != "audit":
            continue
        task = row["task"]
        positions = [[8,25,25,40], [50,25,75,40]]
        queries = TASKS[task]
        scene = {"instances": [], "labels": {}}
        gold = {"targets": {}, "milk_boxes": [[80,21,98,55]]}
        for j,q in enumerate(queries):
            ident = f"object-{j}"
            scene["instances"].append({"id": ident, "bbox": positions[j]})
            scene["labels"][q] = {"id": ident, "status": "accepted"}
            gold["targets"][q] = {"bbox": positions[j], "visibility": "visible"}
        if task == "goal_t0":
            handles = [[8,50,25,55], positions[0], [8,10,25,15]]
            scene["instances"].extend([{"id":"low","bbox":handles[0]}, {"id":"high","bbox":handles[2]}])
            scene["drawer"] = {"handles_low_to_high": ["low","object-0","high"], "outward_unit":[0,-1,0]}
            gold["drawer"] = {"handles_low_to_high":handles, "visibility":"visible", "outward_unit":[0,-1,0]}
        labels["cases"][row["id"]] = gold
        pred["cases"][row["id"]] = {"agentview": scene}
    return index, pred, labels


class Gate(unittest.TestCase):
    def setUp(self):
        self.index, self.pred, self.gold = corpus()

    def first(self, task):
        idx = next(r["id"] for r in self.index["cases"] if r["split"] == "audit" and r["task"] == task)
        return self.pred["cases"][idx]["agentview"], self.gold["cases"][idx]

    def test_split_order_and_counts(self):
        self.assertEqual(len(self.gold["cases"]), 40)
        reordered = list(reversed(copy.deepcopy(self.index["cases"])))
        freeze_split(reordered)
        self.assertEqual(reordered, self.index["cases"][::-1])
        with self.assertRaises(ValueError):
            freeze_split(reordered[:99])

    def test_mock_can_score_but_never_produce_a_live_gate(self):
        result = score(self.index, self.pred, self.gold)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["overall"]["correct"], 50)
        self.assertEqual(result["metrics"]["overall"]["drawer_plan_rate"], 1.)

    def test_abstention_reduces_effective_accuracy_even_when_recalled(self):
        scene,gold = self.first("object_t0")
        scene["labels"]["alphabet soup"] = {"id":None,"status":"unknown"}
        c = grade_case("object_t0", scene, gold)
        self.assertEqual((c["correct"],c["recalled"],c["abstained"]), (0,1,1))

    def test_milk_and_doubly_assigned_can_do_not_pass(self):
        scene,gold = self.first("long_t0")
        scene["instances"][0]["bbox"] = gold["milk_boxes"][0]
        scene["labels"]["tomato sauce"]["id"] = "object-0"
        c = grade_case("long_t0", scene, gold)
        self.assertEqual((c["correct"],c["milk_accepted"],c["duplicate_targets"]), (0,2,1))

    def test_drawer_wrong_sign_and_swapped_levels(self):
        scene,gold = self.first("goal_t0")
        scene["drawer"]["outward_unit"] = [0,1,0]
        self.assertEqual(grade_case("goal_t0", scene, gold)["drawer_plan"],0)
        scene["drawer"]["handles_low_to_high"].reverse()
        self.assertEqual(grade_case("goal_t0", scene, gold)["three_handles"],0)

    def test_missing_decisions_gold_and_frame_lock(self):
        broken = copy.deepcopy(self.pred)
        broken["cases"].pop(next(iter(broken["cases"])))
        with self.assertRaises(ValueError):
            score(self.index, broken, self.gold)
        self.gold["frame_index_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            score(self.index, self.pred, self.gold)

    def test_unreadable_prediction_cannot_receive_credit(self):
        scene,gold = self.first("object_t0")
        gold["targets"]["alphabet soup"] = {"bbox":None,"visibility":"unreadable"}
        c = grade_case("object_t0", scene, gold)
        self.assertEqual((c["correct"], c["accepted_unreadable_or_absent"]), (0,1))

    def test_annotation_template_cannot_open_live_gate(self):
        self.gold["blind_source"] = "unreviewed_template"
        with self.assertRaises(ValueError):
            score(self.index, self.pred, self.gold)

    def test_independent_depth_plane_orients_toward_protruding_handle(self):
        import numpy as np
        k = np.array([[100.,0,50.],[0,100.,50.],[0,0,1.]])
        t = np.array([[1.,0,0,0],[0,0,1.,0],[0,-1.,0,1.],[0,0,0,1.]])
        depth = np.ones((100,100))
        depth[50,50] = .97
        pts = [[40,40],[65,40],[40,68]]
        for face in (pts, list(reversed(pts))):
            actual = drawer_reference(depth,k,t,face,[50,50])
            self.assertTrue(np.allclose(actual["outward_unit"],[0,-1,0]))
            self.assertAlmostEqual(actual["handle_from_face_m"],.03)
        with self.assertRaises(ValueError):
            drawer_reference(depth,k,t,[pts[0]]*3,[50,50])


if __name__ == "__main__":
    unittest.main()
