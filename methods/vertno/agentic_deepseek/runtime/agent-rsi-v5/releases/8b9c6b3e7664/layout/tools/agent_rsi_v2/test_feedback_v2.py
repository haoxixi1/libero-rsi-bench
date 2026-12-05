"""CPU-only feedback checks on synthetic public images, measurements and aggregate scores."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from evidence_v2 import EndObserver, PublicPolicy, Recorder
from feedback_v2 import DIFF_LIMIT, ROLE, digest, export_feedback, image_box, public_event
from process_eval import ProcessObserver


SOURCE = "def run(api, skills, task_meta):\n    return False\n"
SOUP = "alphabet soup"
SECRET = "UNPUBLISHED_FIXTURE_FIELD"


def picture(step):
    # An asymmetric source makes a second flip, a vertical flip, or a camera swap visible.
    y, x = np.indices((5, 9), dtype=np.uint8)
    rgb = np.stack((20*x, 30*y, 0*x+step), axis=2)
    return {"step": step, "eef_pos": [.1, .2, .3], "images": {"agentview": rgb, "wrist": rgb+[0, 0, 10]}}


def gap(step, reason, *, query=SOUP, **fields):
    return dict(kind="observation_gap", step=step, query=query, reason=reason, expected_stage="S1", **fields)


def identity(step, target=SOUP, tid="a1"):
    return {"kind": "identity", "step": step, "query": target, "track_id": tid, "center_xyz": [0, 0, .05],
            "candidate_ids": [tid], "evidence": {"readings": {tid: {"product": target, "visible_words": "Alphabet Soup",
                "ocr": [{"text": "SOUP", "score": .99, "unpublished": SECRET}], "unpublished": SECRET}},
                "unpublished": SECRET}, "unpublished": SECRET}


def contact(step, clear):
    return {"kind": "contact", "step": step, "query": SOUP, "track_id": "a1",
            "goal_xyz": [.1, .2, .3], "eef_xyz": [.1, .2, .3], "eef_quat_xyzw": [0, 0, 0, 1],
            "goal_quat_xyzw": [0, 0, 0, 1], "path_clear": clear, "ik_checked": True}


class PublicFeedback(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.study = Path(tmp.name).resolve()
        self.out = self.study / "feedback"

    def export(self, rows, **changes):
        return export_feedback(self.study, self.out, task="object", parent="fixture-parent",
                               parent_sha=digest(SOURCE.encode()), source=SOURCE, rows=rows, **changes)

    def row(self, i, events=(), success=False, end=4, photos=True):
        path = self.study / "trials" / str(i)
        rec = Recorder(path if photos else None)
        score = ProcessObserver("object", rec.save_event)
        for step in range(end+1):
            obs = picture(step)
            obs["images"]["wrist"] = obs["images"]["wrist"].astype(np.uint8)
            rec.frame(obs)
            if step == 1:
                rec.record_motion(obs, [.1, .2, .3, 0, .2, 0, -1], {"macro_turn_increment": 1})
                rec.record_motion(obs, [.1, .2, .3, 1], {"macro_turn_increment": 1})
            for event in events:
                if event["step"] == step:
                    score(event)
                    rec.observe_process(score)
        frames = rec.finish(official_success=success)
        return {"id": i, "task": "object", "source_role": ROLE, "phase": "baseline", "eid": SECRET+str(i),
                "status": "scored", "result": {"official": {"success_1_0x": success, "success_1_5x": success,
                "steps_taken": end, "macro_turns": 2, "failure_cluster": SECRET}, "process": score.result(end),
                "frame_selection": rec.selection, "frames": frames, "instruction": "find alphabet soup"}}

    def test_recovered_label_then_failed_contact(self):
        row = self.row(1, [gap(0, "no readable label yet"), identity(1), contact(3, False)])
        packet = self.export([row])
        case = packet["examples"][0]
        self.assertEqual(case["chronological_first_failure"]["reason"], "no readable label yet")
        self.assertEqual(case["first_failure_disposition"], "later_stage_pass")
        for key in ("first_failure", "blocking_failure"):
            self.assertEqual((case[key]["kind"], case[key]["stage"], case[key]["state"]), ("contact", 2, "FAIL"))
        self.assertEqual(case["trace_status"], "matched_public_replay")
        self.assertEqual(case["frame_selection"], "unresolved_public_measurement")
        self.assertEqual({v["step"] for v in case["images"]}, {2, 3})
        self.assertEqual(set(case["cameras_at_blocking_step"]), {"agentview", "wrist"})
        self.assertEqual(case["process"]["public_end_step"], 4)
        self.assertTrue(case["process"]["terminal_observation_unscored"])
        cmds = case["macro_commands"]["commands"]
        self.assertEqual(cmds[0]["target_xyz_m"], [.1, .2, .3])
        self.assertEqual(cmds[0]["target_axis_angle_rad"], [0, .2, 0])
        self.assertIsNone(cmds[1]["target_axis_angle_rad"])
        self.assertEqual([r["gripper_command"] for r in cmds], [-1, 1])
        self.assertNotIn(SECRET, json.dumps(packet))

    def test_png_source_hash_flip_local_grid_and_real_patch_reader(self):
        event = gap(3, "two candidates", boxes=[
            {"id": "a1", "bbox": [0, 1, 2, 4], "source_camera": "agentview", "source_step": 2},
            {"id": "w2", "bbox": [4, 0, 9, 5], "source_camera": "wrist", "source_step": 3},
            {"id": "a3", "bbox": [1, 1, 2, 3]},
            {"id": "a4", "bbox": [1, 1, 3, 2], "source_camera": "agentview", "source_step": 0}])
        row = self.row(1, [event])
        original = {p: p.read_bytes() for p in (self.study/"trials"/"1").glob("*/*.png")}
        packet = self.export([row])
        assets = packet["attachments"]
        self.assertEqual(len(assets), 4)
        for asset in assets:
            path = self.study / "trials" / "1" / asset["when"] / (asset["camera"]+".png")
            self.assertEqual(path.read_bytes(), original[path])
            self.assertEqual(digest(original[path]), asset["source_sha256"])
            sent = self.out / asset["file"]
            self.assertEqual(digest(sent.read_bytes()), asset["sha256"])
            self.assertNotEqual(asset["source_sha256"], asset["sha256"])
            with Image.open(path) as a, Image.open(sent) as b:
                np.testing.assert_array_equal(np.asarray(b)[:,:a.width], np.asarray(a)[:, ::-1])
                self.assertEqual(b.width,a.width*(2 if asset["layout"]=="clean_left_annotated_right" else 1))
            self.assertEqual((asset["sensor_width"], asset["height"]), (9, 5))
        measurement = packet["examples"][0]["nearby_public_measurements"][0]
        boxes = measurement["image_boxes"]
        self.assertNotIn("boxes", measurement)
        self.assertEqual((boxes[0]["step"], measurement["step"]), (2, 3))
        self.assertEqual((boxes[0]["bbox_xyxy"], boxes[1]["bbox_xyxy"]), ([7,1,9,4], [0,0,5,5]))
        self.assertEqual((boxes[0]["annotated_bbox_xyxy"],boxes[1]["annotated_bbox_xyxy"]),([16,1,18,4],[9,0,14,5]))
        self.assertEqual([b["box_number"] for b in boxes[:2]],[1,1])
        self.assertEqual([box["status"] for box in boxes], ["attached", "attached", "unverified_source", "no_matching_attachment"])
        self.assertNotIn("bbox_xyxy", boxes[2])
        self.assertNotIn("file", boxes[3])
        from deepseek_v2 import patch_input
        prepared, images, code = patch_input(self.out / "feedback.json")
        self.assertEqual(len(images), 4)
        self.assertEqual(code, SOURCE)
        self.assertNotIn(SECRET, json.dumps(prepared))

    def test_corrupt_original_rejected_before_decode_or_publish(self):
        row = self.row(1, [gap(2, "unavailable")])
        source = self.study / row["result"]["frames"]["before"]["views"]["wrist"]
        source.write_bytes(b"modified raw capture")
        with self.assertRaisesRegex(ValueError, "trial-time SHA-256"):
            self.export([row])
        self.assertFalse(self.out.exists())
        self.assertEqual(source.read_bytes(), b"modified raw capture")

    def test_physical_diagnostics_and_truth_values(self):
        common = dict(query=SOUP, track_id="a1")
        events = [
            identity(0), contact(1, True),
            dict(common, kind="inspection_view", step=1, eye_xyz=[.2,.1,.15], optical_axis_world=[0,1,0],
                 fixed_target_xyz=[.1,.1,.05], wrist_ids={"w1": False,"w2": None, "unpublished": SECRET}),
            dict(common, kind="preclose_observation", step=2, fixed_center=[.1,.1,.05], wrist_between=True),
            dict(common, kind="grip_observation", step=2, source="graspgen", expected_width_m=.042,
                 pre_wrist=True, closed_wrist=None, opening_m=.004, contact=False),
            dict(common, kind="observation_gap", step=2, reason="gripper did not confirm contact", expected_stage="S3"),
            dict(common, kind="grip_recovery", step=3, safe_to_open=False, opening_m=.004)]
        case = self.export([self.row(1, events)])["examples"][0]
        nearby = {e["kind"]: e for e in case["nearby_public_measurements"]}
        for item in events[2:]:
            for key, expected in item.items():
                if key != "wrist_ids":
                    self.assertEqual(nearby[item["kind"]][key], expected)
        self.assertEqual(nearby["inspection_view"]["wrist_ids"], {"w1": False,"w2": None})
        self.assertEqual(case["blocking_failure"]["state"], "UNKNOWN")
        self.assertFalse(nearby["grip_observation"]["contact"])
        self.assertIsNone(nearby["grip_observation"]["closed_wrist"])
        self.assertNotIn(SECRET, json.dumps(case))
        sample = {"step": 3, "xyz": [0,0,.1], "bottom_interval": [.01,.014],
                  "support_z": .012, "margin": .02, "boundary": .002, "local_floor": True}
        public = public_event({"kind":"settled","step":4,"prior_support_sample":dict(sample, unpublished=SECRET)}, [])
        self.assertEqual(public["prior_support_sample"], sample)

    def test_success_and_dependency_recovery(self):
        events = [gap(0, "basket not visible", query="basket"), identity(1, "basket", "a2"),
                  gap(2, "no readable label")]
        case = self.export([self.row(1, events, success=True, end=5)])["examples"][0]
        self.assertEqual(case["first_failure_disposition"], "dependency_identified")
        self.assertIsNone(case["blocking_failure"])
        self.assertIsNone(case["cameras_at_blocking_step"])
        self.assertEqual({a["step"] for a in case["images"]}, {1, 2})
        self.assertEqual(case["frame_selection"], "last_completed_macro")
        self.assertEqual(case["macro_commands"]["commands"][-1]["end_step"],2)

    def test_summary_and_representative_probes_cover_whole_cohort(self):
        rows = []
        for i in range(8):
            reason = "label unreadable" if i < 4 else "target lost"
            row = self.row(i+1, [gap(0, reason)] if i < 6 else [], success=(i >= 6), photos=False)
            row["result"]["official"]["macro_turns"] = 8-i
            rows.append(row)
        packet = self.export(rows)
        self.assertEqual(packet["official_summary"]["success_1_0x"], {"successes": 2, "denominator": 8, "unobserved": 0})
        self.assertEqual(sum(g["count"] for g in packet["first_failure_histogram"]), 8)
        self.assertEqual({g["reason"]:g["count"] for g in packet["first_failure_histogram"] if g["reason"]},
                         {"label unreadable":4, "target lost":2})
        self.assertEqual(len(packet["per_probe"]), 8)
        self.assertEqual([p["slot"] for p in packet["per_probe"]], [f"P{i:02d}" for i in range(1, 9)])
        self.assertEqual({c["slot"] for c in packet["examples"]}, {"P03", "P06"})
        self.assertNotIn(SECRET, json.dumps(packet))

    def test_unobserved_score_and_missing_trace_remain_unknown(self):
        a, b = self.row(1, [], photos=False), self.row(2, [], success=None, photos=False)
        packet = self.export([a,b])
        self.assertEqual(packet["official_summary"]["success_1_0x"], {"successes": 0, "denominator": 1, "unobserved": 1})
        missing = packet["per_probe"][1]
        self.assertIsNone(missing["success"])
        self.assertEqual(missing["blocking_failure"]["state"], "UNKNOWN")
        self.assertEqual(missing["trace_status"], "no_public_event_trace")

    def test_scope_ancestry_and_frozen_diff_truncation(self):
        row = self.row(1, [], photos=False)
        histories = [{"round": x, "task":"object"} for x in range(1,8)]
        diff = "expected patch start\n" + "δ"*3000 + "\nexpected patch end"
        histories[-1].update(change_diff=diff, diff_sha256=digest(diff.encode()), parent_sha256="1"*64, child_sha256="2"*64,
                             decision={"official":{"promoted":False, "validation_rows":[SECRET]},
                                       "exploration":{"retained":True}},
                             observed_probe=[{"case":SECRET,"source_role":ROLE,"process":row["result"]["process"],
                                              "standard_success":False}])
        body = self.export([row], history=histories)
        self.assertEqual(body["history_rounds_omitted"], 0)
        shown = body["recent_patch_history"][-1]
        self.assertTrue(shown["diff_truncated"])
        self.assertEqual(shown["diff_sha256"], digest(diff.encode()))
        self.assertEqual(shown["diff_omitted_chars"], len(diff)-DIFF_LIMIT)
        self.assertTrue(shown["change_diff"].startswith("expected patch start"))
        self.assertTrue(shown["change_diff"].endswith("expected patch end"))
        self.assertEqual(shown["decision"], {"promoted":False,"retained":True})
        self.assertNotIn(SECRET, json.dumps(body))

    def test_reject_unverified_sources_before_reading(self):
        probe = self.row(1, [], photos=False)
        for changes in ({"phase":"r01g"}, {"phase":"final"}, {"source_role":"validation"},
                        {"source_role":None}, {"task":"goal"}, {"id":"../other"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.export([dict(probe, **changes)])
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.export([probe], history=[{"change_diff":"other diff","diff_sha256":"0"*64}])
        for history in ({"task":"goal"}, {"observed_probe":[{"case":1}]},
                        {"observed_probe":[{"source_role":ROLE,"phase":"r01g"}]}):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.export([probe], history=[history])
        real = self.row(2, [gap(1,"missing")])
        other = deepcopy(real)
        other["result"]["frames"]["before"]["views"]["agentview"] = "trials/1/before/agentview.png"
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.export([other])
        self.assertFalse(self.out.exists())

    def test_legacy_box_and_nested_wrist_evidence_do_not_cross_cameras(self):
        assets = [{"camera":"agentview","step":7,"file":"f.png","width":9,"height":5}]
        coords = [1,0,4,3]
        item = public_event({"kind":"identity","step":7,"query":SOUP,"track_id":"a1","bbox":coords,
            "source_camera":"agentview","source_step":7,"evidence":{"wrist_id":"w3","wrist_bbox":coords,
            "wrist_source_camera":"wrist","wrist_source_step":7, "unpublished":SECRET}}, assets)
        fixed, wrist = item["image_boxes"]
        self.assertEqual(fixed["bbox_xyxy"], [5,0,8,3])
        self.assertEqual(wrist["status"], "no_matching_attachment")
        self.assertEqual(wrist["id"], "w3")
        self.assertNotIn("bbox_xyxy", wrist)
        self.assertNotIn(SECRET, json.dumps(item))
        self.assertEqual(image_box({"bbox":[-1,0,4,3]}, assets, camera="agentview", step=7)["status"], "unverified_source")

    def test_public_terminal_step_without_frame_files(self):
        recorder = Recorder()
        self.assertIsNone(recorder.last_public_step)
        recorder.frame({"step":2})
        class End:
            def step_macro(self, action):
                return {"step":8}, None, None, None
        EndObserver(End(), recorder).step_macro(None)
        recorder.frame({"step":4})
        self.assertEqual(recorder.last_public_step, 8)
        self.assertFalse(recorder.pair)

    def test_real_motion_endpoint_and_zero_macro_rejection_are_separate(self):
        rec=Recorder(self.study/"trials"/"3")
        proc=ProcessObserver("object",rec.save_event)
        def frame(step,grip):
            obs=picture(0);obs["step"]=step
            obs["images"]["wrist"]=obs["images"]["wrist"].astype(np.uint8)
            obs["gripper_qpos"]=[grip,-grip]
            rec.frame(obs)
            return obs
        initial=frame(0,.035)
        rec.record_motion(initial,[.1,.2,.3,-1],{"macro_turn_increment":1})
        frame(25,.034)
        events=(
            {"kind":"skill_receipt","step":25,"query":SOUP,"operation":"look_closer","status":"ok","result":"a1",
             "track_id":"a1","start_step":0,"end_step":25,"macro_before":0,"macro_after":1,"macros_used":1,
             "macros_remaining":14,"arguments":{"query":SOUP,"side":"left",SECRET:SECRET}},
            {"kind":"grasp_plan","step":25,"query":SOUP,"phase":"choose","status":"rejected","requested_rank":2,
             "exclusions":{"pre_ik":2,"rejection_examples":[{"reason":"pre_ik","pre_xyz":[.1,.2,.3],SECRET:SECRET}]}},
            {"kind":"skill_receipt","step":25,"query":SOUP,"operation":"pick","status":"rejected","result":False,
             "start_step":25,"end_step":25,"macro_before":1,"macro_after":1,"macros_used":0,"macros_remaining":14,
             "arguments":{"track_id":"a1","kind":"can","grasp_rank":2}, "last_motion":None},
        )
        for event in events:
            proc(event);rec.observe_process(proc)
        frame(449,.033);frame(450,.033)
        frames=rec.finish(False)
        row={"id":3,"task":"object","status":"scored","result":{"instruction":"test","official":
             {"steps_taken":450,"success_1_0x":False,"macro_turns":1},"process":proc.result(end_step=450),
             "frames":frames,"frame_selection":rec.selection}}
        case=self.export([row])["examples"][0]
        self.assertEqual({a["step"] for a in case["images"]},{0,25})
        self.assertTrue(case["evidence_window"]["pictured_motion_preceded_rejection"])
        a,b=case["operation_trace"]["calls"]
        self.assertEqual((a["arguments"]["side"],a["before"]["gripper_opening_m"],a["after"]["gripper_opening_m"]),("left",.07,.068))
        self.assertEqual((b["start_step"],b["end_step"],b["macros_used"],b["result"]),(25,25,0,False))
        self.assertEqual(len(case["macro_commands"]["commands"]),1)
        plan=next(e for e in case["nearby_public_measurements"] if e["kind"]=="grasp_plan")
        self.assertEqual(plan["exclusions"]["rejection_examples"][0]["reason"],"pre_ik")
        self.assertEqual(b["checks"][0]["requested_rank"],2)
        self.assertNotIn(SECRET,json.dumps(case))

    def test_semantic_and_drawer_diagnostics_are_evidence_only(self):
        drawer=public_event({"kind":"drawer_observation","verified":False,"top_match_by_id":{"a2":.9,SECRET:2},
            "middle_template_coverage":.45,"observed_gap_pixels":3,"reason":"two compatible surfaces"},[])
        self.assertEqual((drawer["verified"],drawer["top_match_by_id"],drawer["observed_gap_pixels"]),(False,{"a2":.9},3))
        outcome=public_event({"kind":"inspection_outcome","requested_side":"left","moved_views":1,"matched_views":0},[])
        self.assertEqual((outcome["requested_side"],outcome["matched_views"]),("left",0))
        hint=public_event({"kind":"inspection_pose_hint","partial_word":"SO","source_step":16,"preferred_azimuth_delta_deg":10},[])
        self.assertEqual(hint["partial_word"],"SO")
        wrist=public_event({"kind":"wrist_background","wrist_id":"w3","basket_id":"a2",
            "evidence":{"observed_wrist_rays":55,"basket_depth_matches":52,"fraction":.95,SECRET:1}},[])
        self.assertEqual(wrist["evidence"],{"observed_wrist_rays":55,"basket_depth_matches":52,"fraction":.95})
        checker=ProcessObserver("object")
        for event in (drawer,outcome,hint,wrist):checker(dict(event,step=16,query=SOUP))
        self.assertEqual(checker.result()["progress_units"],0)

    def test_rejection_without_prior_action_has_one_measured_time(self):
        rec=Recorder(self.study/"trials"/"7");proc=ProcessObserver("object",rec.save_event)
        for step in (0,1):
            obs=picture(step);obs["images"]["wrist"]=obs["images"]["wrist"].astype(np.uint8)
            rec.frame(obs)
        proc({"kind":"skill_receipt","operation":"pick","query":SOUP,"status":"rejected","result":False,
              "step":1,"start_step":1,"end_step":1,"macro_before":0,"macro_after":0,"macros_used":0})
        rec.observe_process(proc)
        frames=rec.finish(False)
        self.assertEqual(list(frames),["before"])
        self.assertEqual(frames["before"]["step"],1)
        self.assertFalse(rec.motions)
        self.assertIsNone(rec.window["after_step"])

    def test_no_call_or_motion_does_not_turn_idle_tail_into_evidence(self):
        rec=Recorder(self.study/"trials"/"8")
        for step in (0,449,450):
            obs=picture(0);obs["step"]=step;obs["images"]["wrist"]=obs["images"]["wrist"].astype(np.uint8)
            rec.frame(obs)
        frames=rec.finish(False)
        self.assertEqual(rec.selection,"no_observed_action_or_problem")
        self.assertEqual([f["step"] for f in frames.values()],[0])

    def test_named_robot_observations_only_reach_policy(self):
        class Stub:
            def act(self, observation):
                self.received = observation
                return [0, 0, 0, -1], {"macro_turn_increment": 0}
        target = Stub()
        wrapped = PublicPolicy(target, Recorder())
        data = dict(picture(2), state={"extra": SECRET}, private_labels=SECRET, joint_pos=[.1]*7)
        wrapped.act(data)
        self.assertEqual(set(target.received), {"images", "step", "eef_pos", "joint_pos"})

    def test_invalid_generation_consumes_a_round_without_creating_a_patch(self):
        record = {"kind":"invalid_model_output","round":3,"task":"object","resets":0,
                  "reason":"The response did not select a valid public method.",
                  "decision":{"rejected_generation":True, "private":SECRET}}
        row = self.row(1, [], photos=False)
        with self.assertRaisesRegex(ValueError, "cannot claim"):
            self.export([row], history=[dict(record, change_diff="invented")])
        item = self.export([row], history=[record])["recent_patch_history"][0]
        self.assertEqual((item["round"], item["resets"], item["diff_status"]), (3, 0, "not_applicable"))
        self.assertEqual(item["reason"], record["reason"])
        self.assertNotIn("change_diff", item)
        self.assertNotIn(SECRET, json.dumps(item))


if __name__ == "__main__":
    unittest.main()
