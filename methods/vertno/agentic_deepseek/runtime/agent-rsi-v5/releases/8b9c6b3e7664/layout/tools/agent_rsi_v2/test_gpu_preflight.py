"""Exercise the single-stack launch path offline. No GPU result is published by this test."""
import copy
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import campaign_v2
import gpu_preflight as probe
from gate_a_frames import read, save
from preflight_lock import BACKEND, GRASP_FILES, SCHEMA, STARTS, VIEWS, VISION_WEIGHTS, canonical, validate_preflight
from providers.grasp import GraspClient
from providers.vision_geometry import encode_mask, pixel_box
from test_skills_v2 import cabinet_scene, cylinder, instance, receptacle


COURSE = Path(__file__).resolve().parents[2]
ARCHIVES = Path(os.environ.get("S24_PUBLIC_V1_DATA",COURSE / "reports/agent-rsi/2026-11-30-training/archives"))
INDEX = Path(os.environ.get("S24_DEV_INDEX",COURSE / "reports/agent-rsi/2026-12-01-v2/gate-a-index.json"))


class PreflightScopeTests(unittest.TestCase):
    def test_technical_checks_only_use_registered_public_probes(self):
        from rsi_engine_v2 import load_legacy
        from rsi_store_v2 import preregister
        reader = load_legacy(COURSE / "tools/agent_rsi")
        _, dev = reader.read_protocol(COURSE / "course_resource/Group Project/libero-rsi-bench")
        plan = preregister(dev)
        for task, ids in STARTS.items():
            expected = {ep["episode_id"] for ep in dev if ep["task_key"] == task + "_t0"
                        and ep["init_state_id"] in (1, 3)}
            self.assertEqual(set(ids), expected)
            self.assertEqual(expected, set(plan["smoke"]) & set(plan["probe"][task]))
            self.assertTrue(expected < set(plan["probe"][task]))
            self.assertTrue(expected.isdisjoint(plan["validation"][task]))
        self.assertEqual(set(plan["smoke"]), {eid for ids in STARTS.values() for eid in ids})


class CameraFixture:
    def __init__(self):
        self.manifest = {"schema": "air5023-vision-lock-v1", "artifacts": {k: {"sha256": v} for k,v in VISION_WEIGHTS.items()},
                         "settings": {"segmentation": "sam3.1-still", "reader": "managed-llama-server", "device": "cuda:0",
                                      "retina_masks": True, "input_shape_hw": [256, 256], "runtime": {"fixture": True}}}
        self.fp = "sha256:" + sha256(canonical(self.manifest)).hexdigest()
        self.calls = 0

    def reset(self):
        pass

    def provider_lock(self):
        return {"lock": self.manifest, "provider_fingerprint": self.fp}

    def health(self):
        return {"status": "ready", "attestation": "content-locked", "backend": BACKEND, "provider_fingerprint": self.fp}

    def analyze(self, obs, queries, *, view):
        self.calls += 1
        handles, cabinet = cabinet_scene()
        items = handles + [cabinet, receptacle(.10, 0)]
        for idx, label in enumerate(("can", "carton", "black bowl", "plate", "ramekin")):
            items.append(instance(label, label, cylinder(idx/10, 0)))
        items.append(instance("second", "can", cylinder(-.1,0)))
        lookup = {"alphabet soup":"can", "tomato sauce":"second", "basket":"basket-a", "milk":None,
                  "middle drawer handle":"h1", "black bowl between the plate and the ramekin":"black bowl"}
        for idx, item in enumerate(items):
            mask = np.zeros((256, 256), bool)
            mask[idx:idx+9, idx:idx+12] = True
            item.update(mask=encode_mask(mask), bbox=pixel_box(mask))
            if item["label"] in ("can","carton"):
                product = {"can":"alphabet soup", "second":"tomato sauce", "carton":None}[item["id"]]
                item["identity"] = {"product":product, "visible_words":product or "", "ocr":[]}
        return {"provider_fingerprint": self.fp, "backend":BACKEND, "step":0, "view":view, "shape_hw":[256,256],
                "instances":items, "timing":{}, "labels":{q:{"id":lookup.get(q,q)} for q in queries}}


class PreflightTests(unittest.TestCase):
    def test_grasp_lock_rejects_wrong_live_config_or_changed_checkpoints(self):
        with TemporaryDirectory() as folder:
            cfg = Path(folder)/"graspgen_franka_panda.yml"
            cfg.write_bytes(b"test")
            meta = {"gripper_name":"franka_panda", "model_name":"test", "gripper_config":str(cfg)}
            client = GraspClient()
            digests = {cfg.name:sha256(b"test").hexdigest()}
            with patch.object(client, "_request", return_value=meta):
                first = client.verify_stack(cfg, digests)
                self.assertEqual(client.verify_stack(cfg,digests,first), first)
                cfg.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError,"artifact"):
                    client.verify_stack(cfg,digests,first)
            with patch.object(client, "_request", return_value={**meta,"gripper_config":str(cfg.parent/"wrong.yml")}):
                with self.assertRaisesRegex(ValueError,"configuration"):
                    client.verify_stack(cfg,digests)

    @unittest.skipUnless(INDEX.is_file() and ((ARCHIVES/"training-campaign-10.tar").is_file() or (ARCHIVES/"runs/campaign/frames/10").is_dir()), "archived public starts unavailable")
    def test_recorded_frames_and_two_real_cli_entry_points(self):
        from rsi_engine_v2 import parser as engine_parser, run_cli
        camera = CameraFixture()
        sampler = Mock()
        sampler.stop.return_value = {"samples":10, "peak_used_mib":1400, "total_mib":24000}
        grasp = Mock()
        grasp.candidates.return_value = [(np.eye(4), .9)]
        grasp.verify_stack.return_value = {"metadata":{"gripper_name":"franka_panda","model_name":"fixture",
                                                       "gripper_config":"/fixture/graspgen_franka_panda.yml"},
                                           "files":GRASP_FILES, "signatures":{k:[] for k in GRASP_FILES}, "port":5557}
        with TemporaryDirectory() as folder:
            base = Path(folder)
            seedlock = base/"original.json"
            save(seedlock, {"assets":{"fixture":True},"simulator":{"fixture":True},"determinism":{"sim":"fixture"}})
            args = probe.parser().parse_args(["--project",folder,"--archives",str(ARCHIVES),"--index",str(INDEX),
                                              "--out",str(base/"preflight"),"--v1-lock",str(seedlock)])
            with (patch.object(probe,"VisionClient",return_value=camera), patch.object(probe,"GraspClient",return_value=grasp),
                  patch.object(probe,"GpuSampler",return_value=sampler), patch.object(probe.subprocess,"check_output",return_value="fixture"),
                  patch.object(probe.metadata,"version",return_value="fixture")):
                probe.run(args)
            runtime, report = args.out/"runtime.json", args.out/"gpu-preflight.json"
            result = read(report)
            self.assertEqual(camera.calls,16)
            self.assertEqual(len(list((args.out/"overlays").glob("*.png"))),16)
            self.assertTrue(all(result["checks"].values()))
            self.assertEqual(result["schema"],SCHEMA)
            validate_preflight(result, read(runtime))
            for view in VIEWS:
                self.assertAlmostEqual(result["package_decisions"][view]["abstention_fraction"],1/3)
            changed = copy.deepcopy(result)
            for case in STARTS["goal"]:
                changed["cases"][case]["drawer"]["fit_valid"] = False
            with self.assertRaises(ValueError):
                validate_preflight(changed,read(runtime))
            repo = COURSE/"course_resource/Group Project/libero-rsi-bench"
            flags = ["--repo",str(repo),"--study",str(base/"study")]
            with self.assertRaisesRegex(ValueError,"seed receipt|zero-demo"):
                run_cli(engine_parser().parse_args(flags+["init","--backend","libero","--runtime-lock",str(runtime),
                                                            "--gpu-preflight",str(report)]))
            opts = campaign_v2.parser().parse_args(flags+["--backend","libero","--send","--key-file",str(base/"unused"),
                                                         "--runtime-lock",str(runtime),"--gpu-preflight",str(report)])
            with (patch.object(campaign_v2.engine,"live_stack",side_effect=ValueError("different live stack")) as live,
                  patch.object(campaign_v2,"generation") as paid):
                with self.assertRaisesRegex(ValueError,"different live stack"):
                    campaign_v2.run(opts)
                live.assert_called_once()
                save(report,{"schema":"air5023-gate-a-v2","passed":True})
                with self.assertRaisesRegex(ValueError,"preflight"):
                    campaign_v2.run(opts)
                paid.assert_not_called()


if __name__ == "__main__":
    unittest.main()
