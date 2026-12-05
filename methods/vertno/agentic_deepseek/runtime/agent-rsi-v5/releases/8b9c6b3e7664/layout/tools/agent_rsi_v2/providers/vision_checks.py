"""CPU contract checks. Injected masks and replies are fixtures, never measurement of recognition quality."""
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .identity import LlamaReader, WorkerFp8Reader, interpret, make_cards, parse_reply
from .ocr import PaddleText
from .vision import SceneService, VisionClient, decode_mask
from .vision_geometry import Tracks, encode_mask, frame_arrays, pixel_box, world_points
from .vision_models import DinoSam, Sam31Still, cgroup_headroom
from .vision_server import make_server, unpack_frame
from .vision_fingerprint import lock_files
from . import vision_server

SHAPE = (24, 42)


def rectangle(x, y, w, h):
    mask = np.zeros(SHAPE, dtype=bool)
    mask[y:y+h, x:x+w] = True
    return mask


def detection(name, x, y=7, w=5, h=7, score=.85):
    return {"label": name, "score": score, "mask": rectangle(x, y, w, h)}


def observation(step=0):
    rgb = np.zeros(SHAPE+(3,), dtype="uint8")
    rgb[:, :, 0] = np.arange(SHAPE[1], dtype="uint8")
    rgb[:, :, 2] = 110
    k = [[75, 0, 21], [0, 77, 12], [0, 0, 1]]
    t = np.eye(4)
    t[0, 0] = -1
    depth = np.full(SHAPE, .6, dtype="float32")
    depth[0, 0] = np.nan
    return {"step": step, "images": {"agentview": rgb, "wrist": rgb.copy()},
            "depth": {"agentview": depth, "wrist": depth},
            "camera_intrinsics": {"agentview": k, "robot0_eye_in_hand": k},
            "camera_extrinsics": {"agentview": t, "robot0_eye_in_hand": t}, "eef_pos": [.2, .1, .3]}


class Backend:
    name = "synthetic-contract-only"

    def __init__(self, entries):
        self.entries, self.calls, self.releases = entries, [], 0

    def propose(self, rgb, concepts):
        self.calls.append(tuple(concepts))
        return [x for x in self.entries if x["label"] in concepts]

    def release(self):
        self.releases += 1


class Reader:
    keep_with_detector = False

    def __init__(self, names=()):
        self.names = names
        self.pictures = []

    def identify(self, pictures, *, candidate_count=None):
        self.pictures.append(pictures)
        return {"items": [{"number": i, "product": name, "visible_words": name.upper(), "graphic": ""}
                          for i, name in enumerate(self.names, 1)]}

    def release(self):
        pass


class Text:
    def __init__(self, text=""):
        self.text = text
        self.crops = []

    def read(self, crop):
        self.crops.append(crop)
        return [{"text": self.text, "score": .94}] if self.text else []


def service(entries, names=(), line=""):
    return SceneService(Backend(entries), Reader(names), Text(line))


class ContractTests(unittest.TestCase):
    def test_rle_non_square_and_public_depth_transform(self):
        for mask in [rectangle(0, 0, 4, 3), np.zeros(SHAPE, bool), np.ones(SHAPE, bool)]:
            np.testing.assert_array_equal(decode_mask(encode_mask(mask)), mask)
        with self.assertRaises(ValueError):
            decode_mask({"shape": [2, 3], "counts": [2, 7]})
        obs = observation()
        _, depth, k, t, _ = frame_arrays(obs, "agentview")
        pts = world_points(rectangle(0, 0, 2, 1), depth, k, t)
        np.testing.assert_allclose(pts, [[20*.6/75, -12*.6/77, .6]])
        np.testing.assert_array_equal(frame_arrays(obs, "robot0_eye_in_hand")[3], t)

    def test_categories_are_retained_without_guessing_a_winner(self):
        data = [detection("black bowl", 3), detection("bowl", 3), detection("black bowl", 20),
                detection("gripper finger", 12), detection("gripper finger", 31)]
        svc = service(data)
        scene = svc.analyze("s", observation(), ["bowl", "black bowl", "gripper finger"])
        self.assertEqual(scene["shape_hw"], list(SHAPE))
        self.assertEqual(len(scene["instances"]), 4)
        obj = scene["instances"][0]
        self.assertEqual(set(obj["categories"]), {"bowl", "black bowl"})
        self.assertEqual(obj["bbox"], [3, 7, 8, 14])
        np.testing.assert_array_equal(decode_mask(obj["mask"]), data[0]["mask"])
        self.assertEqual(len(obj["points"]), 35)
        self.assertIsNone(scene["labels"]["black bowl"]["id"])
        self.assertIsNone(scene["labels"]["gripper finger"]["id"])
        repeated = svc.analyze("s", observation(), ["black bowl", "bowl", "gripper finger"], view="agentview")
        self.assertEqual(len(svc.backend.calls), 1)
        self.assertTrue(all(o["continuous"] for o in repeated["instances"]))
        wrist = svc.analyze("s", observation(), ["gripper finger"], view="robot0_eye_in_hand")
        self.assertEqual(len(wrist["instances"]), 2)
        self.assertTrue(all(o["id"].startswith("w") and not o["points"] for o in wrist["instances"]))

    def test_packages_exclusive_conflicts_abstain_and_reacquisition_rereads(self):
        data = [detection("can", 3), detection("can", 25)]
        svc = service(data, ["alphabet soup", "tomato sauce"])
        q = ["alphabet soup", "tomato sauce"]
        first = svc.analyze("s", observation(), q)
        results = [first["labels"][key]["id"] for key in q]
        self.assertEqual(len(set(results)), 2)
        self.assertNotIn(None, results)
        self.assertEqual(first["timing"]["packages_read"], 2)
        second = svc.analyze("s", observation(1), q)
        self.assertEqual(second["timing"]["packages_read"], 0)
        self.assertEqual(second["instances"][0]["identity"]["observed_step"], 0)
        svc.backend.entries = []
        missing = svc.analyze("s", observation(2), q)
        self.assertIsNone(missing["labels"][q[0]]["id"])
        self.assertFalse(missing["instances"])
        svc.backend.entries = data
        svc.reader.names = ["alphabet soup", "alphabet soup"]
        duplicate = svc.analyze("s", observation(3), q)
        self.assertEqual(duplicate["timing"]["packages_read"], 2)
        self.assertIsNone(duplicate["labels"]["alphabet soup"]["id"])
        self.assertEqual(duplicate["labels"]["alphabet soup"]["evidence"]["reason"], "ambiguous_packages")
        other = service(data[:1], ["tomato sauce"], "MILK")
        bad = other.analyze("s", observation(), ["tomato sauce"])
        self.assertIsNone(bad["labels"]["tomato sauce"]["id"])
        self.assertEqual(bad["instances"][0]["identity"]["reason"], "contradictory_readings")
        wrong = service([detection("carton", 4)], ["alphabet soup"])
        self.assertEqual(wrong.analyze("s", observation(), q)["instances"][0]["identity"]["reason"],
                         "incompatible_container")

    def test_moved_wrist_rechecks_package_with_same_pixel_location(self):
        svc = service([detection("can", 8)], ["alphabet soup"])
        first = svc.analyze("s", observation(), ["alphabet soup"], view="wrist")
        self.assertIsNotNone(first["labels"]["alphabet soup"]["id"])
        changed = observation(1)
        changed["images"]["wrist"][7:14, 8:13, 0] = 160
        svc.reader.names = ["tomato sauce"]
        next_view = svc.analyze("s", changed, ["alphabet soup", "tomato sauce"], view="wrist")
        self.assertEqual(next_view["timing"]["packages_read"], 1)
        self.assertIsNone(next_view["labels"]["alphabet soup"]["id"])
        self.assertIsNotNone(next_view["labels"]["tomato sauce"]["id"])

    def test_upright_masks_and_recognition_cards(self):
        rgb = observation()["images"]["agentview"]
        masks = [rectangle(4, 7, 5, 7), rectangle(30, 2, 3, 6)]
        masks[0][8, 5] = False
        objs = [{"id": f"a{i}", "bbox": pixel_box(m), "mask": m, "categories": ["can"]}
                for i, m in enumerate(masks)]
        pictures, crops = make_cards(rgb, objs)
        np.testing.assert_array_equal(np.asarray(pictures[0]), rgb[:, ::-1])
        self.assertEqual(np.asarray(crops[0])[0, 0, 0], 8)
        self.assertEqual(np.asarray(crops[0])[0, -1, 0], 4)
        np.testing.assert_array_equal(np.asarray(crops[0])[1, 3], [127, 127, 127])
        self.assertGreater(pictures[1].height, pictures[0].height)
        raw = {"items": [{"number": 1, "product": "milk", "visible_words": "MILK"},
                         {"number": 1, "product": "tomato sauce", "visible_words": "tomato sauce"}]}
        self.assertIsNone(interpret(raw, objs, [[], []])["a0"]["product"])
        self.assertEqual(parse_reply(json.dumps(raw)), raw)
        with self.assertRaises(ValueError):
            parse_reply("I guess it is milk")

    def test_spatial_and_drawer_use_distinct_measured_instances(self):
        svc = service([detection("plate", 2), detection("black bowl", 15), detection("ramekin", 31)])
        query = "black bowl between the plate and the ramekin"
        a = svc.analyze("s", observation(), [query])
        self.assertEqual(a["labels"][query]["id"], a["instances"][1]["id"])
        ambiguous = service([*svc.backend.entries, detection("black bowl", 22)])
        self.assertIsNone(ambiguous.analyze("s", observation(), [query])["labels"][query]["id"])
        handles = [detection("drawer handle", x) for x in (3, 16, 30)]
        svc = service(handles)
        obs = observation()
        for i, d in enumerate(handles):
            obs["depth"]["agentview"][d["mask"]] = .5+i*.05
        query = "handle of the middle drawer"
        first = svc.analyze("s", obs, [query])
        self.assertEqual(first["labels"][query]["id"], first["instances"][1]["id"])
        svc.backend.entries = handles[:2]
        obs["step"] = 1
        self.assertIsNone(svc.analyze("s", obs, [query])["labels"][query]["id"])

    def test_tracker_uses_public_hand_displacement_but_abstains_at_a_crossing(self):
        m = rectangle(0, 1, 3, 4)
        def item(center, mask):
            return {"center": np.array(center, dtype=float), "mask": mask, "categories": ["can"]}
        tr = Tracks("agentview")
        start = item([0, 0, 0], m)
        tr.assign([start], 1, np.zeros(3))
        moved = item([0, 0, .2], rectangle(10, 7, 4, 5))
        tr.assign([moved], 2, np.array([0, 0, .2]))
        self.assertEqual(moved["id"], start["id"])
        tr = Tracks("agentview")
        old = [item([0, -.02, 0], m), item([0, .02, 0], m)]
        tr.assign(old, 1, None)
        cross = item([0, 0, 0], m)
        tr.assign([cross], 2, None)
        self.assertNotIn(cross["id"], [v["id"] for v in old])
        self.assertFalse(cross["continuous"])

    def test_actual_loopback_reset_payload_and_session_isolation(self):
        svc = service([detection("can", 7)])
        with make_server(svc, 0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                a, b = [VisionClient(server.server_port, timeout=3) for _ in range(2)]
                self.assertEqual(a.health()["backend"], svc.backend.name)
                for client in (a, b):
                    sc = client.analyze(observation(4), ["can"])
                    self.assertFalse(sc["instances"][0]["continuous"])
                    self.assertEqual(sc["geometry"]["world_points"], "fixed_public_rgbd")
                with self.assertRaisesRegex(RuntimeError, "step decreased"):
                    a.analyze(observation(2), ["can"])
                self.assertTrue(a.reset()["reset"])
                a.analyze(observation(0), ["can"])
                self.assertTrue(b.analyze(observation(4), ["can"])["instances"][0]["continuous"])
                self.assertEqual(a.analyze(observation(3), ["can"], view="wrist")["instances"][0]["points"], [])
            finally:
                server.shutdown()
                thread.join()
        with self.assertRaises(ValueError):
            unpack_frame({"shape_hw": [4000, 42]})

    def test_native_dino_sam2_adapter_batches_and_restores_frame(self):
        net = DinoSam.__new__(DinoSam)
        net.dino = Mock()
        net.sam = Mock()
        net.torch = SimpleNamespace(inference_mode=nullcontext)
        net.device, net.resident, net.frame_key = "cpu", False, None
        net.box_cap, net.box_threshold, net.text_threshold = 16, .25, .22
        class Batch(dict):
            def to(self, device):
                return self
        net.processor = Mock(return_value=Batch())
        hook = Mock()
        net.predictor = hook
        def masks(box, multimask_output):
            self.assertFalse(multimask_output)
            h, w = SHAPE
            rows = np.zeros((len(box), 1, h, w), dtype=bool)
            for i, (x0, y0, x1, y1) in enumerate(box.astype(int)):
                rows[i, 0, y0:y1, x0:x1] = True
            return (rows[0] if len(rows) == 1 else rows, np.ones(len(rows)), None)
        hook.predict.side_effect = masks
        rgb = observation()["images"]["agentview"]
        d = {"text_labels": ["can", "plate"], "scores": np.array([.9, .8]),
             "boxes": np.array([[1, 2, 6, 10], [11, 8, 20, 14]])}
        net.processor.post_process_grounded_object_detection.return_value = [d]
        got = net.propose(rgb, ["can", "plate"])
        self.assertEqual(len(got), 2)
        np.testing.assert_array_equal(hook.set_image.call_args.args[0], rgb[:, ::-1])
        self.assertEqual(pixel_box(got[0]["mask"]), [36, 2, 41, 10])
        np.testing.assert_array_equal(hook.predict.call_args.kwargs["box"], d["boxes"])
        d["text_labels"], d["scores"], d["boxes"] = ["can"], np.array([.9]), d["boxes"][:1]
        self.assertEqual(len(net.propose(rgb, ["can"])), 1)
        self.assertEqual(hook.set_image.call_count, 1)
        net.release()
        hook.reset_predictor.assert_called_once()

    def test_sam31_still_adapter_reuses_bgr_embedding_and_restores_grid(self):
        arr = rectangle(1, 2, 5, 8)
        fake = Mock()
        value = Mock()
        value.detach.return_value.cpu.return_value.numpy.return_value = arr[None]
        fake.return_value = [SimpleNamespace(masks=SimpleNamespace(data=value),
                                             boxes=SimpleNamespace(conf=np.asarray([.82]), cls=np.asarray([0.])),
                                             orig_shape=SHAPE)]
        net = Sam31Still.__new__(Sam31Still)
        net.predictor, net.frame_key, net.device = fake, None, "cpu"
        rgb = observation()["images"]["agentview"]
        module = SimpleNamespace(SAM3SemanticPredictor=Mock())
        with patch.dict("sys.modules", {"ultralytics.models.sam": module}):
            got = net.propose(rgb, ["plate", "basket"])
            got2 = net.propose(rgb, ["plate"])
            fake.return_value[0].orig_shape = (128, 128)
            with self.assertRaisesRegex(ValueError, "original image grid"):
                net.propose(rgb, ["plate"])
            fake.return_value[0].orig_shape = SHAPE
            fake.return_value[0].boxes.cls = np.asarray([1.])
            with self.assertRaisesRegex(ValueError, "class indices"):
                net.propose(rgb, ["plate"])
        np.testing.assert_array_equal(fake.set_image.call_args.args[0], rgb[:, ::-1, ::-1])
        self.assertEqual(fake.set_image.call_count, 1)
        self.assertEqual([item.kwargs["text"] for item in fake.call_args_list[:3]], [["plate"], ["basket"], ["plate"]])
        self.assertEqual([o["label"] for o in got], ["plate", "basket"])
        np.testing.assert_array_equal(got2[0]["mask"], arr[:, ::-1])

    def test_sam31_device_switch_keeps_pristine_cpu_weights_and_reloads_when_ram_is_low(self):
        self.assertEqual(cgroup_headroom(2048, 2030, {"inactive_file":1500, "file_dirty":90, "file_writeback":10}),1418)
        self.assertEqual(cgroup_headroom(2048, 2030, {"total_inactive_file":900, "total_dirty":1100}),18)
        self.assertEqual(cgroup_headroom(2048, 2070, {}),0)
        class Tensor:
            device = SimpleNamespace(type="cpu")
            def numel(self):
                return 4
            def element_size(self):
                return 4
        class Tiny:
            def __init__(self):
                self.trace = []
            def parameters(self):
                return [Tensor()]
            def buffers(self):
                return []
        class Predict:
            disk_reads = 0
            def __init__(self):
                self.model = self.cached_image = None
                self.prompts = []
            def get_model(self):
                type(self).disk_reads += 1
                return Tiny()
            def setup_model(self, model=None, verbose=True):
                self.model = model if model is not None else self.get_model()
                self.model.trace.append("device transfer")
            def set_image(self, image):
                self.cached_image = image
            def reset_image(self):
                self.cached_image = None
            def reset_prompts(self):
                self.prompts.clear()
            def __call__(self, *, text):
                self.prompts.append(text)
                return [SimpleNamespace(masks=None, boxes=None)]
        instances = []
        def build(overrides):
            self.assertTrue(overrides["retina_masks"])
            predictor = Predict()
            instances.append(predictor)
            return predictor
        module = SimpleNamespace(SAM3SemanticPredictor=build)
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
        rgb = observation()["images"]["wrist"]
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"ultralytics.models.sam": module, "torch": fake_torch}):
            path = Path(tmp)/"sam3.1_multiplex.pt"
            path.write_bytes(b"tiny-fixture")
            for available, reads, expected_source in [(3*1024**3, 1, "cpu_template"), (0, 2, "checkpoint")]:
                Predict.disk_reads = 0
                net = Sam31Still(path)
                with patch.object(net, "_host_available", return_value=available), patch.object(net, "_cuda_bytes", return_value=0):
                    net.propose(rgb, ["can"])
                    first = instances[-1]
                    self.assertIsNotNone(first.cached_image)
                    if available:
                        self.assertIsNot(net.cpu_template, first.model)
                        self.assertEqual(net.cpu_template.trace, [])
                    net.release()
                    self.assertIsNone(first.cached_image)
                    self.assertEqual(first.prompts, [])
                    net.propose(rgb, ["gripper finger"])
                    self.assertEqual(Predict.disk_reads, reads)
                    events = net.take_transitions()
                    self.assertEqual([e["event"] for e in events], ["sam31_activate", "sam31_release", "sam31_activate"])
                    self.assertEqual(events[-1]["source"], expected_source)
                    self.assertEqual(events[1]["cuda_allocated_after_bytes"], 0)
                    self.assertIsNotNone(events[0]["checkpoint_build_seconds"])
                    if available:
                        self.assertIsNone(events[-1]["checkpoint_build_seconds"])
                    else:
                        self.assertIn("host_headroom", events[-1]["fallback_reason"])
                    net.close()
                    self.assertIsNone(net.cpu_template)
            net = Sam31Still(path)
            with patch.object(net, "_host_available", return_value=3*1024**3), patch.object(net, "_cuda_bytes", return_value=0):
                net.propose(rgb, ["can"])
                self.assertIsNotNone(net.cpu_template)
                net.release_for_reader(5*1024**3)
                self.assertIsNone(net.cpu_template)
                self.assertEqual(net.take_transitions()[-1]["fallback_reason"], "insufficient_host_headroom_for_reader")

    @unittest.skipUnless(find_spec("torch") is not None, "Install PyTorch to test with real CPU parameter storage")
    def test_real_pytorch_cpu_template_remains_independent_of_working_module(self):
        import torch
        class Predict:
            disk_reads = 0
            def get_model(self):
                type(self).disk_reads += 1
                model = torch.nn.Linear(2, 2)
                with torch.no_grad():
                    model.weight.fill_(4)
                model.register_buffer("scale", torch.tensor(3.))
                return model.eval()
            def setup_model(self, model=None, verbose=True):
                self.model = model.to("cpu").eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"sam3.1_multiplex.pt"
            path.write_bytes(b"tiny-fixture")
            net = Sam31Still(path)
            with patch.object(net, "_host_available", return_value=3*1024**3), patch.object(net, "_cuda_bytes", return_value=0):
                first = Predict()
                net._activate(first)
                with torch.no_grad():
                    first.model.weight.fill_(17)
                    first.model.scale.fill_(9)
                second = Predict()
                net._activate(second)
                self.assertEqual(Predict.disk_reads, 1)
                self.assertTrue(torch.equal(second.model.weight, torch.full((2,2), 4.)))
                self.assertEqual(float(second.model.scale), 3.)
                self.assertNotEqual(second.model.weight.data_ptr(), net.cpu_template.weight.data_ptr())
                self.assertNotEqual(second.model.scale.data_ptr(), net.cpu_template.scale.data_ptr())

    def test_geometry_queries_skip_packaging_and_charge_only_explicit_model_calls(self):
        class Counting(Reader):
            def identify(self, pictures, *, candidate_count=None):
                self.last_usage = {"provider":"llama.cpp", "prompt_tokens":173, "completion_tokens":28}
                return super().identify(pictures)
        svc = SceneService(Backend([detection("can", 2), detection("gripper finger", 25)]),
                           Counting(["alphabet soup"]), Text())
        obs = observation()
        for view in ("agentview","wrist"):
            result = svc.analyze("s", obs, ["can", "gripper finger"], view=view)
            self.assertFalse(result["model_usage"])
        self.assertEqual(len(svc.reader.pictures), 0)
        named = svc.analyze("s", obs, ["alphabet soup", "gripper finger"], view="wrist")
        self.assertEqual(named["model_usage"], [svc.reader.last_usage])
        self.assertTrue(named["labels"]["alphabet soup"]["id"].startswith("w"))
        same = svc.analyze("s", obs, ["alphabet soup", "gripper finger"], view="wrist")
        self.assertEqual(same["model_usage"], [])
        geometry = svc.analyze("s", observation(1), ["can", "gripper finger"], view="wrist")
        self.assertTrue(all("identity" not in item for item in geometry["instances"]))
        self.assertEqual(len(svc.reader.pictures), 1)

    def test_paddle_adapter_bgr_and_real_llama_loopback_wire(self):
        ocr = PaddleText.__new__(PaddleText)
        ocr.pipeline = Mock()
        ocr.pipeline.predict.return_value = [{"rec_texts": ["MILK"], "rec_scores": [.91]}]
        rgb = observation()["images"]["agentview"]
        self.assertEqual(ocr.read(rgb), [{"text": "MILK", "score": .91}])
        np.testing.assert_array_equal(ocr.pipeline.predict.call_args.args[0], rgb[:, :, ::-1])
        received = []
        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                payload = json.dumps({"choices":[{"message":{"content":json.dumps({"items":[]})}}],
                                      "usage":{"prompt_tokens":129,"completion_tokens":15}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        with HTTPServer(("127.0.0.1", 0), Endpoint) as srv:
            t = Thread(target=srv.handle_request, daemon=True)
            t.start()
            reader = LlamaReader(port=srv.server_port, timeout=3)
            self.assertEqual(reader.identify([Image.fromarray(rgb), Image.fromarray(rgb)]), {"items":[]})
            self.assertEqual(reader.last_usage, {"provider":"llama.cpp", "prompt_tokens":129,"completion_tokens":15})
            t.join()
        path, request = received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        content = request["messages"][0]["content"]
        self.assertEqual([c["type"] for c in content], ["image_url", "image_url", "text"])
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_provider_lock_hashes_actual_bytes_and_rejects_semantic_drift(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            data, conf = base/"weight", base/"config"
            data.write_bytes(b"abcdef")
            conf.write_bytes(b"{}")
            expected = base/"resource_manifest.json"
            rows = [{"name": "weight", "algo": "sha256", "size": 6, "digest": hashlib.sha256(b"abcdef").hexdigest()},
                    {"name": "config", "algo": "git-sha1", "size": 2,
                     "digest": hashlib.sha1(b"blob 2"+bytes(1)+b"{}").hexdigest()}]
            expected.write_text(json.dumps(rows))
            files = {"reader/model": data, "reader/config": conf}
            cfg = {"threshold": .25, "frame_shape_hw": list(SHAPE)}
            cache = base/"cache.json"
            lock = lock_files(files, cfg, manifest=expected, cache=cache)
            self.assertRegex(lock.fingerprint, r"^sha256:[0-9a-f]{64}$")
            self.assertEqual(lock_files(files, cfg, manifest=expected, cache=cache).fingerprint, lock.fingerprint)
            self.assertNotEqual(lock_files(files, {**cfg,"threshold": .26}).fingerprint, lock.fingerprint)
            svc = SceneService(Backend([detection("can", 3)]), Reader(), Text(), artifact_lock=lock, frame_shape=SHAPE)
            with make_server(svc, 0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    client = VisionClient(server.server_port, timeout=3)
                    self.assertEqual(client.health()["provider_fingerprint"], lock.fingerprint)
                    self.assertEqual(client.provider_lock()["lock"]["artifacts"]["reader/config"]["bytes"], 2)
                    self.assertEqual(client.analyze(observation(), ["can"])["provider_fingerprint"], lock.fingerprint)
                    obs = observation()
                    obs["images"]["agentview"] = np.zeros((9, 9, 3), "u1")
                    del obs["depth"]["agentview"]
                    with self.assertRaisesRegex(RuntimeError, "frozen resolution"):
                        client.analyze(obs, ["can"])
                    data.write_bytes(b"badsha")
                    with self.assertRaisesRegex(RuntimeError, "503"):
                        client.health()
                finally:
                    server.shutdown()
                    thread.join()
            with self.assertRaisesRegex(ValueError, "Download digest"):
                lock_files(files, cfg, manifest=expected, cache=cache)
            self.assertEqual(service([]).health()["provider_fingerprint"], "mock-injected")
            unverified = SceneService(Backend([]), Reader(), Text(), fingerprint=None)
            self.assertIsNone(unverified.health()["provider_fingerprint"])

    def test_isolated_fp8_worker_environment_protocol_and_lifetime(self):
        with TemporaryDirectory() as folder:
            worker = WorkerFp8Reader(sys.executable, folder, device="cpu", timeout=3)
            self.assertIn("python", worker.environment())
            # This small local stand-in verifies process lifecycle and PNG transport, not a model.
            code = ("import base64,json,sys; from io import BytesIO; from PIL import Image\n"
                    "for line in sys.stdin:\n"
                    " p=json.loads(line)['pictures']; shape=Image.open(BytesIO(base64.b64decode(p[0]))).size\n"
                    " print(json.dumps({'reply': {'items':[], 'size':shape, 'count':len(p)}}),flush=True)")
            worker.command, worker.params = [sys.executable, "-B", "-c", code], []
            pic = Image.fromarray(observation()["images"]["wrist"])
            try:
                result = worker.identify([pic, pic])
                self.assertEqual(result["size"], [SHAPE[1], SHAPE[0]])
                process = worker.child
                self.assertEqual(worker.identify([pic, pic])["count"], 2)
                self.assertIs(worker.child, process)
            finally:
                worker.release()
            self.assertIsNone(worker.child)

    def test_production_cli_attests_selected_paths_before_accepting_requests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"sam2"
            package.mkdir()
            (package/"__init__.py").write_text("")
            (package/"config.yaml").write_text("model: fixture")
            for folder in ["dino", "det", "rec"]:
                (root/folder).mkdir()
            for name in ("dino/config.json", "dino/model.safetensors", "det/inference.onnx", "det/inference.yml",
                         "rec/inference.onnx", "rec/inference.yml", "s2.pt", "llama", "q.gguf", "v.gguf"):
                (root/name).write_bytes(("fixture-"+name).encode())
            receipt = root/"receipt.json"
            args = ["vision", "--dino", str(root/"dino"), "--sam2-root", str(root), "--sam2", str(root/"s2.pt"),
                    "--ocr-det", str(root/"det"), "--ocr-rec", str(root/"rec"), "--llama-server", str(root/"llama"),
                    "--gguf", str(root/"q.gguf"), "--mmproj", str(root/"v.gguf"), "--port", "0",
                    "--frame-shape", str(SHAPE[0]), str(SHAPE[1]), "--provider-lock-out", str(receipt)]
            received = []
            def loopback(scene, port):
                server = make_server(scene, port)
                start = server.serve_forever
                def once():
                    t = Thread(target=start, daemon=True)
                    t.start()
                    try:
                        c = VisionClient(server.server_port, timeout=3)
                        received.append((c.health(), c.analyze(observation(), ["can"])))
                    finally:
                        server.shutdown()
                        t.join()
                server.serve_forever = once
                return server
            with (
                patch.object(sys, "argv", [*args, "--segmentation", "dino-sam2"]), patch.object(sys, "path", sys.path.copy()),
                patch.object(vision_server, "DinoSam", return_value=Backend([detection("can", 2)])),
                patch.object(vision_server, "PaddleText", return_value=Text()),
                patch.object(vision_server, "make_server", side_effect=loopback),
            ):
                vision_server.main()
            saved = json.loads(receipt.read_text())
            self.assertEqual(received[0][0]["provider_fingerprint"], saved["provider_fingerprint"])
            self.assertEqual(received[0][1]["provider_fingerprint"], saved["provider_fingerprint"])
            self.assertEqual(received[0][1]["labels"]["can"]["id"], "a1")
            self.assertIn("sam2/runtime/config.yaml", saved["lock"]["artifacts"])
            self.assertIn("provider/identity_worker.py", saved["lock"]["artifacts"])
            self.assertIn("reader/mmproj", saved["lock"]["artifacts"])
            # Exercise the default SAM 3.1 CLI and ensure changing parking alone changes its fingerprint.
            for name in ("ultralytics", "clip"):
                (root/name).mkdir()
                (root/name/"__init__.py").write_text("")
            (root/"sam3.1_multiplex.pt").write_bytes(b"fixture")
            del args[args.index("--provider-lock-out"):]
            args.extend(["--sam31-checkpoint", str(root/"sam3.1_multiplex.pt")])
            locks = []
            for parking in ("auto", "reload"):
                dest = root/("lock-"+parking+".json")
                flags = [*args, "--sam31-parking", parking, "--provider-lock-out", str(dest)]
                with (
                    patch.object(sys, "argv", flags), patch.object(sys, "path", [str(root), *sys.path]),
                    patch.object(vision_server, "Sam31Still", return_value=Backend([detection("can", 2)])),
                    patch.object(vision_server, "PaddleText", return_value=Text()),
                    patch.object(vision_server, "make_server", side_effect=loopback),
                ):
                    vision_server.main()
                locked = json.loads(dest.read_text())
                self.assertEqual(locked["lock"]["settings"]["sam31_parking"], parking)
                self.assertTrue(locked["lock"]["settings"]["retina_masks"])
                self.assertIn("sam31/checkpoint", locked["lock"]["artifacts"])
                locks.append(locked["provider_fingerprint"])
            self.assertNotEqual(*locks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
