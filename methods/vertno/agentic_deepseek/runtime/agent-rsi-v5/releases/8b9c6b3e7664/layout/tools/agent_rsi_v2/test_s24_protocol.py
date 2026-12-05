"""S2.4 protocol regressions. No simulator, network, model or recorded scores are produced."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import active_preflight as active
from package_evidence import joined_package_words
from physical_milestones import summarize_physical
from preflight_lock import (BACKEND, GRASP_FILES, INDEX_SHA, SCHEMA, STARTS, VIEWS, VISION_WEIGHTS,
                            canonical, passed_checks, validate_preflight)
from process_eval import ProcessObserver, TARGETS
from rsi_engine_v2 import shared_v0_smoke


def sha(data):
    return sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def native(task, episode, macro=2, end=30):
    return {"episode_id": episode, "task_key": task + "_t0", "split": "dev", "macro_turns": macro,
            "steps_taken": end, "success_1_0x": False, "success_1_5x": False}


def identity(query, fixed_id, step):
    event = {"kind": "identity", "query": query, "track_id": fixed_id, "step": step, "source_camera": "agentview",
             "source_step": step, "center_xyz": [.1, .2, .3], "bbox": [35, 20, 50, 40], "candidate_ids": [fixed_id]}
    if query == "basket":
        event["evidence"] = {"reason": "unique_category", "candidate_ids": [fixed_id]}
    else:
        wrist_id = "w-" + fixed_id
        reading = {"product": query, "visible_words": query.upper(), "ocr": [], "observed_step": step,
                   "observed_view": "wrist"}
        event["evidence"] = {"fixed_id": fixed_id, "wrist_id": wrist_id, "wrist_source_camera": "wrist",
                             "wrist_source_step": step, "wrist_bbox": [10, 20, 45, 50],
                             "wrist_evidence": {"reason": "unique_readable_package", "readings": {wrist_id: reading}}}
    return event


def write_trial(folder, task, episode, fp, fixed_ids=None):
    folder.mkdir()
    queries = active.REQUIRED[task]
    events = [identity(q, fixed_ids[i] if fixed_ids else "a" + str(i), 10 * i) for i, q in enumerate(queries)]
    result = {"official": native(task, episode), "process": {"issues": [], "provider_errors": []}}
    save(folder / "result.json", result)
    commands = [{"step": step, "command": [.1, .2, .3, 0., 0., 0., -1.], "eef": [.1, .2, .4]} for step in (0, 8)]
    save(folder / "commands.json", commands)
    (folder / "measurements.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    sequence = 0
    for event in events:
        q, fixed_id, step = event["query"], event["track_id"], event["step"]
        capture = folder / "public" / ("s%04d" % step)
        capture.mkdir(parents=True)
        save(capture / "robot.json", {"step": step})
        np.savez_compressed(capture / "geometry.npz", depth=np.full((256, 256), 1., dtype=np.float32))
        for camera in (("agentview",) if q == "basket" else VIEWS):
            sequence += 1
            im = Image.new("RGB", (256, 256), (step, sequence, 0))
            im.save(capture / (camera + ".png"))
            tid = event["evidence"]["wrist_id"] if camera == "wrist" else fixed_id
            evidence = event["evidence"].get("wrist_evidence", event["evidence"])
            label = "basket" if q == "basket" else "can"
            selected = q if camera == "wrist" or q == "basket" else label
            answer = {"step": step, "view": camera, "shape_hw": [256, 256], "provider_fingerprint": fp,
                      "instances": [{"id": tid, "label": label, "bbox": event["bbox"]}],
                      "labels": {selected: {"id": tid, "status": "accepted", "evidence": evidence}}}
            save(folder / ("visual-%03d.json" % sequence),
                 {"step": step, "view": camera, "queries": [selected], "result": answer})


def static_fixture():
    manifest = {"schema": "air5023-vision-lock-v1", "artifacts": {k: {"sha256": v} for k, v in VISION_WEIGHTS.items()},
                "settings": {"segmentation": "sam3.1-still", "reader": "managed-llama-server", "device": "cuda:0",
                             "retina_masks": True, "input_shape_hw": [256, 256]}}
    runtime = {k: {"fixture": True} for k in ("simulator", "assets", "dependencies", "determinism")}
    fp = "sha256:" + sha(canonical(manifest))
    runtime.update(vision=manifest, provider_fingerprint=fp, grasp={
        "files": dict(GRASP_FILES), "signatures": {k: [] for k in GRASP_FILES}, "port": 5557,
        "metadata": {"gripper_name": "franka_panda", "model_name": "test",
                     "gripper_config": "/fixture/graspgen_franka_panda.yml"}})
    cases = {}
    for task, episodes in STARTS.items():
        for eid in episodes:
            cases[eid] = {"task": task, "core_detected": task in ("goal", "spatial"),
                          "views": {v: {"shape_hw": [256, 256], "masks_valid": True, "seconds": .1,
                                        "readings": ["fixture"]} for v in VIEWS},
                          "grasp": {"poses": 1}, "drawer": {"fit_valid": task == "goal"}}
    gpu = {"samples": 1, "peak_used_mib": 10, "total_mib": 100}
    checks = passed_checks(cases, gpu)
    raw = {"schema": SCHEMA, "frame_index_sha256": INDEX_SHA, "backend": BACKEND, "provider_fingerprint": fp,
           "runtime_sha256": sha(canonical(runtime)), "cases": cases, "checks": checks, "gpu": gpu,
           "passed": all(checks.values())}
    return runtime, raw


class ActiveProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.runtime, self.static = static_fixture()
        self.fp = self.runtime["provider_fingerprint"]
        self.episodes = {}
        for task, episodes in STARTS.items():
            for eid in episodes:
                self.episodes[eid] = {"task": task, "folder": eid}
                if task in active.REQUIRED:
                    write_trial(self.base / eid, task, eid, self.fp)
        save(self.base / "runtime.json", self.runtime)
        save(self.base / "static.json", self.static)
        self.summary = {"cases": self.episodes, "provider_fingerprint": self.fp, "deepseek_generations": 0,
                        "formal_episode_delta": 0, "sources_sha256": active.skill_source_hash()}
        save(self.base / "summary.json", self.summary)

    def case(self, task):
        eid = STARTS[task][0]
        return active.active_case(self.base / eid, eid, task, self.fp)

    def combined(self):
        return active.combine(self.base / "static.json", self.base / "runtime.json", self.base)

    def test_combined_accepts_active_objects_with_original_static_failures_preserved(self):
        result = self.combined()
        validate_preflight(result, self.runtime)
        self.assertTrue(result["passed"])
        self.assertEqual(self.static, result["static"])
        self.assertEqual(result["static_sha256"], sha(canonical(self.static)))
        for task in active.REQUIRED:
            self.assertFalse(result["static"]["checks"][task + "_core"])
            self.assertTrue(result["effective_checks"][task + "_core"])
            self.assertEqual([c["episode_id"] for c in result["active"]["cases"][task]], list(STARTS[task]))
            self.assertTrue(active.checked_active(self.case(task), task))

    def test_two_separate_incomplete_starts_cannot_be_joined(self):
        result = self.combined()
        a, b = result["active"]["cases"]["long"]
        del a["observed"]["tomato sauce"]
        del b["observed"]["alphabet soup"]
        self.assertFalse(active.checked_active(a, "long"))
        self.assertFalse(active.checked_active(b, "long"))
        with self.assertRaises(ValueError):
            validate_preflight(result, self.runtime)

    def test_category_or_one_can_id_cannot_establish_two_package_identities(self):
        partial = self.case("object")
        evidence = partial["observed"]["alphabet soup"]["event"]["evidence"]
        reading = next(iter(evidence["wrist_evidence"]["readings"].values()))
        reading["visible_words"] = "red can"
        self.assertFalse(active.checked_active(partial, "object"))
        eid = STARTS["long"][0]
        duplicate_folder = self.base / "duplicate"
        write_trial(duplicate_folder, "long", eid, self.fp, fixed_ids=["a0", "a1", "a1"])
        duplicate = active.active_case(duplicate_folder, eid, "long", self.fp)
        soup = duplicate["observed"]["alphabet soup"]["event"]
        sauce = duplicate["observed"]["tomato sauce"]["event"]
        self.assertEqual(soup["track_id"], sauce["track_id"])
        self.assertTrue(active.valid_identity(sauce), "Both names individually read correctly in this fixture")
        self.assertTrue(active.case_provenance(duplicate, "long"))
        self.assertFalse(active.checked_active(duplicate, "long"))

    def test_active_data_cannot_move_to_a_different_registered_start(self):
        result = self.combined()
        first, second = result["active"]["cases"]["object"]
        first["native"]["episode_id"] = second["episode_id"]
        self.assertFalse(active.checked_active(first, "object"))
        eid = first["episode_id"]
        with self.assertRaises(ValueError):
            active.active_case(self.base / eid, second["episode_id"], "object", self.fp)
        result["active"]["cases"]["object"] = [second, second]
        with self.assertRaises(ValueError):
            validate_preflight(result, self.runtime)

    def test_matching_provider_and_images_from_the_other_camera_do_not_fill_a_missing_view(self):
        eid = STARTS["object"][0]
        folder = self.base / eid
        wrist = folder / "public/s0010/wrist.png"
        wrist.unlink()
        self.assertTrue((wrist.parent / "agentview.png").is_file())
        with self.assertRaises(ValueError):
            active.active_case(folder, eid, "object", self.fp)

    def test_same_provider_must_return_the_matching_frame_and_wrist_can(self):
        eid = STARTS["object"][0]
        folder = self.base / eid
        wrist_file = next(p for p in folder.glob("visual-*.json") if active.load(p)["view"] == "wrist")
        original = active.load(wrist_file)
        for reason, mutate in (
            ("returned a different time", lambda r: r.update(step=999)),
            ("returned the other camera", lambda r: r.update(view="agentview")),
            ("did not observe that can", lambda r: r.update(instances=[])),
            ("did not read its label", lambda r: r.update(labels={})),
        ):
            with self.subTest(reason):
                capture = deepcopy(original)
                mutate(capture["result"])
                save(wrist_file, capture)
                try:
                    case = active.active_case(folder, eid, "object", self.fp)
                except ValueError:
                    continue
                self.assertFalse(active.checked_active(case, "object"))

    def test_a_complete_first_start_does_not_excuse_a_misidentified_second_start(self):
        report = self.combined()
        a, b = report["active"]["cases"]["object"]
        self.assertTrue(active.checked_active(a, "object"))
        b["observed"].pop("alphabet soup")
        validate_preflight(report, self.runtime)
        b["native"]["episode_id"] = a["episode_id"]
        with self.assertRaises(ValueError):
            validate_preflight(report, self.runtime)

    def test_two_partial_views_need_both_original_wrist_readings_and_fixed_instances(self):
        eid = STARTS["object"][0]
        folder = self.base / eid
        query, tid, wid = "alphabet soup", "a1", "w-a1"
        later = folder / "public/s0020"
        copytree(folder / "public/s0010", later)
        save(later / "robot.json", {"step": 20})
        captures = {(d["view"], d["step"]): d for p in folder.glob("visual-*.json") if (d := active.load(p))}
        fixed, wrist = captures["agentview", 10], captures["wrist", 10]
        sights = []
        center = [.1, .2, .3]
        for step, words, ocr, eye in ((10, "PHABET SOUP", "PHABE", [.26, .2, .4]),
                                      (20, "ALPHA SOU", "SOU", [.1, .36, .4])):
            reading = {"product": None, "reason": "insufficient_readable_evidence", "model_category": query,
                       "visible_words": words, "ocr": [{"text": ocr, "score": .98}], "observed_view": "wrist",
                       "observed_step": step}
            sight = {"fixed_id": tid, "wrist_id": wid, "fixed_center": center, "eye_xyz": eye,
                     "wrist_source_camera": "wrist", "wrist_source_step": step, "unique_fixed_and_wrist": True,
                     "continuous": True, "readings": {wid: reading}}
            sights.append(sight)
            sem = deepcopy(wrist)
            sem["step"] = sem["result"]["step"] = step
            sem["result"]["labels"][query] = {"id": None, "status": "unknown", "evidence": {
                "reason": "unresolved_packaging", "readings": {wid: reading}}}
            save(folder / ("visual-fragment-%d.json" % step), sem)
        fixed["step"] = fixed["result"]["step"] = 20
        save(folder / "visual-fixed-20.json", fixed)
        events = [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]
        proof = joined_package_words(query, tid, sights)
        self.assertEqual(proof["overlap"], "pha")
        events[-1].update(step=20, source_step=20, center_xyz=center, evidence={
            "fixed_id": tid, "assembled_words": proof, "views": sights})
        (folder / "measurements.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        case = self.case("object")
        self.assertTrue(active.checked_active(case, "object"))
        self.assertEqual({(v["camera"], v["step"]) for v in case["observed"][query]["views"]},
                         {(c, s) for c in VIEWS for s in (10, 20)})
        fixed10 = next(p for p in folder.glob("visual-*.json")
                       if active.load(p)["view"]=="agentview" and active.load(p)["step"]==10)
        original_fixed = active.load(fixed10)
        missing = deepcopy(original_fixed)
        missing["result"]["instances"][0]["id"] = "another-fixed-id"
        save(fixed10, missing)
        with self.assertRaises(ValueError):
            self.case("object")
        save(fixed10, original_fixed)
        first = folder / "visual-fragment-10.json"
        sem = active.load(first)
        self.assertIsNone(sem["result"]["labels"][query]["id"])
        sem["result"]["labels"][query]["evidence"]["readings"][wid]["visible_words"] = "SOMETHING ELSE"
        save(first, sem)
        with self.assertRaises(ValueError):
            self.case("object")

    def test_cached_fixed_reading_is_bound_to_the_frame_that_read_the_text(self):
        eid = STARTS["object"][0]
        folder = self.base / eid
        q, tid = "alphabet soup", "a1"
        reading = {"product": q, "visible_words": "ALPHABET SOUP", "observed_view": "agentview",
                   "observed_step": 0, "ocr": []}
        events = [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]
        events[-1]["evidence"] = {"reason": "unique_readable_package", "readings": {tid: reading}}
        (folder / "measurements.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        for step in (0, 10):
            asked = "tomato sauce" if step == 0 else q
            label = {"id": tid if step == 10 else None, "status": "accepted" if step == 10 else "unknown",
                     "evidence": {"readings": {tid: reading}}}
            reply = {"instances": [{"id": tid}], "labels": {asked: label}, "step": step, "view": "agentview",
                     "shape_hw": [256, 256], "provider_fingerprint": self.fp}
            save(folder / ("visual-semantic-%d.json" % step),
                 {"step": step, "view": "agentview", "queries": [asked], "result": reply})
        case = self.case("object")
        self.assertTrue(active.checked_active(case, "object"))
        self.assertEqual({v["step"] for v in case["observed"][q]["views"]}, {0, 10})
        (folder / "visual-semantic-0.json").unlink()
        with self.assertRaises(ValueError):
            self.case("object")

    def test_incidental_observation_uses_the_label_query_actually_sent(self):
        eid = STARTS["object"][0]
        folder = self.base / eid
        events = [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]
        events[-1]["evidence"]["observed_while_querying"] = "tomato sauce"
        (folder / "measurements.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        p = next(path for path in folder.glob("visual-*.json") if active.load(path)["view"] == "wrist")
        saved = active.load(p)
        saved["queries"] = ["tomato sauce"]
        saved["result"]["labels"]["tomato sauce"] = saved["result"]["labels"].pop("alphabet soup")
        saved["result"]["labels"]["tomato sauce"].update(id=None, status="unknown")
        save(p, saved)
        self.assertTrue(active.checked_active(self.case("object"), "object"))
        saved["queries"] = ["alphabet soup"]
        save(p, saved)
        with self.assertRaises(ValueError):
            self.case("object")

    def test_original_static_content_runtime_and_eight_start_registry_are_bound(self):
        result = self.combined()
        for name, mutate in (
            ("static digest alone", lambda r: r.pop("static")),
            ("modified static body", lambda r: r["static"]["gpu"].update(peak_used_mib=11)),
            ("other runtime", lambda r: r["static"].update(runtime_sha256="0" * 64)),
            ("other source", lambda r: r["active"].update(sources_sha256="a" * 64)),
            ("different provider", lambda r: r["active"].update(provider_fingerprint="same-model-name")),
            ("missing start", lambda r: r["active"]["registered_starts"]["long"].pop()),
            ("paid run", lambda r: r["active"].update(paid_calls=1)),
        ):
            with self.subTest(name):
                modified = deepcopy(result)
                mutate(modified)
                with self.assertRaises((KeyError, ValueError)):
                    validate_preflight(modified, self.runtime)
        for key, value in (("formal_episode_delta", 1), ("deepseek_generations", 1), ("provider_fingerprint", "other")):
            with self.subTest(key):
                save(self.base / "summary.json", {**self.summary, key: value})
                with self.assertRaises(ValueError):
                    self.combined()

    def test_static_geometry_masks_and_gpu_checks_cannot_be_replaced_by_active_ids(self):
        for check in ("drawer", "mask", "gpu"):
            with self.subTest(check):
                raw = deepcopy(self.static)
                if check == "drawer":
                    for eid in STARTS["goal"]:
                        raw["cases"][eid]["drawer"]["fit_valid"] = False
                elif check == "mask":
                    raw["cases"][STARTS["spatial"][0]]["views"]["wrist"]["masks_valid"] = False
                else:
                    raw["gpu"]["samples"] = 0
                raw["checks"] = passed_checks(raw["cases"], raw["gpu"])
                save(self.base / "static.json", raw)
                result = self.combined()
                self.assertFalse(result["passed"])
                with self.assertRaises(ValueError):
                    validate_preflight(result, self.runtime)

    def test_source_and_command_times_obey_native_end_and_fresh_measurement(self):
        base = self.case("object")
        self.assertTrue(active.checked_active(base, "object"))
        for timestamp in (-1, 31, 11, True, 2.5):
            with self.subTest(wrist=timestamp):
                case = deepcopy(base)
                data = case["observed"]["alphabet soup"]
                data["event"]["evidence"]["wrist_source_step"] = timestamp
                next(v for v in data["views"] if v["camera"] == "wrist")["step"] = timestamp
                self.assertFalse(active.checked_active(case, "object"))
        for label, changes in (("no action before reading", [10]), ("duplicate", [0, 0]),
                               ("after native end", [0, 90]), ("noninteger", [0, 1.5]),
                               ("unordered", [8, 0]), ("before start", [-1, 8])):
            with self.subTest(commands=label):
                case = deepcopy(base)
                case["macro_steps"] = changes
                case["native"]["macro_turns"] = len(changes)
                self.assertFalse(active.checked_active(case, "object"))
        for key, value in (("step", 45), ("source_step", 12), ("source_camera", "unregistered")):
            with self.subTest(source=key):
                case = deepcopy(base)
                case["observed"]["alphabet soup"]["event"][key] = value
                self.assertFalse(active.checked_active(case, "object"))
        for key, value in (("steps_taken", -1), ("steps_taken", 7), ("success_1_0x", 0), ("success_1_5x", None)):
            with self.subTest(native=key, value=value):
                case = deepcopy(base)
                case["native"][key] = value
                self.assertFalse(active.checked_active(case, "object"))


class ArchivedSingleCanTest(unittest.TestCase):
    def test_real_dev026_observations_and_byte_hashes(self):
        stage = Path(__file__).resolve().parent
        course = next((p for p in stage.parents if (p / "course_cache").is_dir()), None)
        override = os.environ.get("S24_PUBLIC_SINGLE_CAN")
        relative = Path("course_cache/agent-rsi/plan-a-20261202/s23-reference/remaining-two/trials/2")
        folder = Path(override) if override else (course / relative if course else None)
        if folder is None or not (folder / "result.json").is_file():
            self.skipTest("Optional S23 dev_026 public archive unavailable. Set S24_PUBLIC_SINGLE_CAN to its trial directory.")
        official = active.load(folder / "result.json")["official"]
        self.assertEqual((official["episode_id"], official["split"], official["task_key"]), ("dev_026", "dev", "object_t0"))
        fp = active.load(next(folder.glob("visual-*.json")))["result"]["provider_fingerprint"]
        case = active.active_case(folder, "dev_026", "object", fp)
        self.assertTrue(active.checked_active(case, "object"))
        self.assertEqual((case["macro_steps"], case["native"]["steps_taken"]), ([0], 450))
        self.assertIs(case["native"]["success_1_0x"], False)
        self.assertIs(case["native"]["success_1_5x"], False)
        visual_hashes = {}
        for source in folder.glob("visual-*.json"):
            record = active.load(source)
            visual_hashes.setdefault((record["view"], record["step"]), set()).add(sha(source.read_bytes()))
        for q, expected in (("basket", {("agentview", 0)}), ("alphabet soup", {("agentview", 25), ("wrist", 25)})):
            views = case["observed"][q]["views"]
            self.assertEqual({(v["camera"], v["step"]) for v in views}, expected)
            for view in views:
                frame = folder / "public" / ("s%04d" % view["step"])
                png = (frame / (view["camera"] + ".png")).read_bytes()
                with Image.open(BytesIO(png)) as im:
                    self.assertEqual(im.size, (256, 256))
                self.assertEqual(sha(png), view["png_sha256"])
                self.assertEqual(sha((frame / "geometry.npz").read_bytes()), view["geometry_sha256"])
                bindings = set(view["visual_sources"].values())
                self.assertTrue(bindings)
                self.assertTrue(bindings <= visual_hashes[view["camera"], view["step"]])
        for key, name in (("measurements_sha256", "measurements.jsonl"), ("commands_sha256", "commands.json"),
                          ("native_result_sha256", "result.json")):
            self.assertEqual(sha((folder / name).read_bytes()), case[key])


def transfer_events(q="alphabet soup", tid="can-a", start=0):
    hull = [[-.06, -.06], [.06, -.06], [.06, .06], [-.06, .06]]
    goal = [0., 0., .13]
    events = [
        identity(q, tid, start),
        {"kind": "contact", "eef_xyz": goal, "goal_xyz": goal, "eef_quat_xyzw": [0, 0, 0, 1],
         "goal_quat_xyzw": [0, 0, 0, 1], "path_clear": True, "ik_checked": True},
        {"kind": "lift", "object_before_xyz": [0, 0, .04], "object_after_xyz": [0, 0, .08],
         "eef_before_xyz": [0, 0, .05], "eef_after_xyz": [0, 0, .09], "table_z_m": 0.,
         "source_bottom_z": .001, "same_id": True, "wrist_between": True, "closed_wrist": True,
         "opening_m": .045, "below_interval_m": [.018, .023], "contact_verified": True},
        {"kind": "delivery", "container_id": "basket", "object_xy": [0, 0], "eef_xyz": goal, "goal_xyz": goal,
         "container_hull_xy": hull, "bottom_gap_interval_m": [.005, .012], "object_radius_m": .02,
         "container_margin_m": .05, "safe_to_open": True, "opening_path_clear": True, "wrist_before_open": True},
        {"kind": "release", "container_id": "basket", "jaws_opened": True, "grasp_confirmed": True,
         "target_residual_m": .001, "opening_before_m": .045, "opening_after_m": .08},
        {"kind": "settled", "container_id": "basket", "object_xyz": [0, 0, .1], "container_hull_xy": hull,
         "object_bottom_interval_z": [.011, .016], "container_z_range": [.01, .06], "retreat_eef_xyz": [0, 0, .19],
         "same_id": True, "released": True, "object_radius_m": .02, "container_margin_m": .05,
         "object_boundary_margin_q03_m": .015, "gripper_opening_m": .08, "release_step": start + 4,
         "release_eef_xyz": goal, "release_object_xyz": [0, 0, .10],
         "prior_support_sample": {"step": start + 4, "xyz": [0, 0, .1], "bottom_interval": [.011, .016],
                                  "support_z": .01, "margin": .05, "boundary": .015, "local_floor": True},
         "local_support_visible": True, "visible_settled": True},
    ]
    return [dict(e, step=start+i, query=q, track_id=tid) for i, e in enumerate(events)]


def process_row(task, events, standard=False, extended=False):
    observer = ProcessObserver(task)
    for event in events:
        observer(event)
    return {"task": task, "status": "scored", "result": {
        "process": observer.result(), "official": {"success_1_0x": standard, "success_1_5x": extended}}}


class PhysicalMilestoneTests(unittest.TestCase):
    def test_ordered_lift_delivery_release_and_native_outcomes_are_independent(self):
        seq = transfer_events()
        # The last three observations arrive without a measured lift, or on a different object.
        no_lift = process_row("object", [*seq[:2], *seq[3:]], standard=True, extended=True)
        no_contact = process_row("object", [seq[0], *seq[2:]])
        changed_id = process_row("object", [*seq[:3], *[dict(e, track_id="other") for e in seq[3:]]], extended=True)
        no_open = process_row("object", [*seq[:4], seq[5]])
        complete = process_row("object", seq)
        rows = [no_lift, no_contact, changed_id, no_open, complete]
        self.assertEqual([r["result"]["process"]["prefix_by_target"]["alphabet soup"] for r in rows], [2, 1, 3, 4, 5])
        rows.append({**complete, "status": "interrupted"})
        summary = summarize_physical(rows)
        self.assertEqual(summary["totals"], {"episodes": 5, "standard": 1, "extended": 2,
                         "one_physical_subgoal": 3, "two_physical_subgoals": 2})
        self.assertEqual(summary["tasks"]["object"]["by_object"]["alphabet soup"], {"S3": 3, "S4": 2, "S5": 1})
        self.assertEqual(summary["tasks"]["long"]["episodes"], 0)

    def test_two_distinct_verified_lifts_count_as_two_subgoals_in_one_long_episode(self):
        a = transfer_events("alphabet soup", "a1", 0)[:3]
        b = transfer_events("tomato sauce", "a2", 4)[:3]
        row = process_row("long", a + b)
        summary = summarize_physical([row])["tasks"]["long"]
        self.assertEqual((summary["episodes"], summary["one_physical_subgoal"], summary["two_physical_subgoals"]), (1, 1, 1))
        self.assertEqual(summary["by_object"], {q: {"S3": 1, "S4": 0, "S5": 0} for q in ("alphabet soup", "tomato sauce")})
        self.assertEqual((summary["standard"], summary["extended"]), (0, 0))


def smoke_rows(prefix=0):
    rows = []
    for task, episodes in STARTS.items():
        for eid in episodes:
            slot = len(rows)
            rows.append({"task": task, "eid": eid, "slot": slot, "id": slot + 1, "phase": "smoke",
                         "bundle": "fixture-frozen-v0", "module": "fixture-shared-" + task, "status": "scored",
                         "result": {"official": native(task, eid), "wall_sec": 30., "policy_error": None,
                                    "process": {"prefix_by_target": {q: prefix for q in TARGETS[task]},
                                                "issues": [], "provider_errors": []},
                                    "gpu": {"samples": 3, "peak_used_mib": 2000, "total_mib": 24000}}})
    return rows


class SharedControlSmokeTests(unittest.TestCase):
    def test_a_safe_weak_shared_v0_is_retained_with_capability_and_time_recorded(self):
        rows = smoke_rows()
        report = shared_v0_smoke(rows, "libero")
        self.assertTrue(report["passed"])
        self.assertFalse(report["engineering_reference_criteria_if_applied_to_v0"])
        self.assertFalse(any(report["critical_motion_by_task"].values()))
        self.assertEqual(report["scored"], 8)
        self.assertTrue(report["valid_native_counts_and_outcomes"])
        self.assertIsNotNone(report["task_mix_projection"])
        for row in rows:
            row["result"]["wall_sec"] = 1000.
        self.assertTrue(shared_v0_smoke(rows, "libero")["passed"], "Wall time remains a measured cost of the shared control")
        self.assertTrue(shared_v0_smoke(smoke_rows(prefix=5), "libero")["engineering_reference_criteria_if_applied_to_v0"])

    def test_mock_cannot_authorize_live_execution_and_seven_slots_are_incomplete(self):
        rows = smoke_rows()
        report = shared_v0_smoke(rows, "mock")
        self.assertTrue(report["mock_schedule_rehearsed"])
        self.assertFalse(report["passed"])
        self.assertFalse(shared_v0_smoke(rows[:-1], "libero")["passed"])
        rows[-1]["status"] = "interrupted"
        self.assertFalse(shared_v0_smoke(rows, "libero")["passed"])

    def test_safety_health_memory_and_native_results_gate_eight_completed_slots(self):
        for reason, mutate in (
            ("unsafe release", lambda r: r["process"]["issues"].append({"kind": "unsafe_release"})),
            ("perception fault", lambda r: r["process"]["provider_errors"].append("vision")),
            ("policy fault", lambda r: r.update(policy_error="fixture exception")),
            ("no telemetry", lambda r: r["gpu"].update(samples=0)),
            ("out of memory", lambda r: r["gpu"].update(peak_used_mib=r["gpu"]["total_mib"])),
            ("invalid short cap", lambda r: r["official"].update(macro_turns=16)),
            ("missing native decision", lambda r: r["official"].pop("success_1_5x")),
            ("truthy score", lambda r: r["official"].update(success_1_0x=1)),
        ):
            with self.subTest(reason):
                rows = smoke_rows(prefix=5)
                mutate(rows[0]["result"])
                self.assertFalse(shared_v0_smoke(rows, "libero")["passed"])
        rows = smoke_rows()
        long_row = next(row for row in rows if row["task"] == "long")
        long_row["result"]["official"]["macro_turns"] = 25
        self.assertTrue(shared_v0_smoke(rows, "libero")["passed"])
        long_row["result"]["official"]["macro_turns"] = 26
        self.assertFalse(shared_v0_smoke(rows, "libero")["passed"])

    def test_all_eight_registered_starts_and_the_same_v0_are_required(self):
        for reason, mutate in (
            ("same start twice", lambda rows: rows[1].update(eid=rows[0]["eid"], result=deepcopy(rows[0]["result"]))),
            ("wrong native start", lambda rows: rows[0]["result"]["official"].update(episode_id=rows[1]["eid"])),
            ("wrong native task", lambda rows: rows[0]["result"]["official"].update(task_key="long_t0")),
            ("unregistered split", lambda rows: rows[0]["result"]["official"].update(split="fixture-other")),
            ("not a smoke ledger row", lambda rows: rows[0].update(phase="fixture-other")),
            ("different v0 bundle", lambda rows: rows[0].update(bundle="another-candidate")),
        ):
            with self.subTest(reason):
                rows = smoke_rows()
                mutate(rows)
                self.assertFalse(shared_v0_smoke(rows, "libero")["passed"])


if __name__ == "__main__":
    unittest.main()
