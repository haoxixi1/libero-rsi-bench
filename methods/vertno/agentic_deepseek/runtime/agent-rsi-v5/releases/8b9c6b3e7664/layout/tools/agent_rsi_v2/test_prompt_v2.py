"""Offline checks for the cloud input, response accounting and restricted policy interface."""
import ast
import base64
import copy
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

sys.dont_write_bytecode = True
import deepseek_v2 as cloud
import policy_review_v2 as policy

HERE = Path(__file__).resolve().parent
COURSE = next(p for p in HERE.parents if (p/"course_resource"/"Group Project"/"libero-rsi-bench"/"protocol"/"tasks_manifest.json").is_file())
BENCH = COURSE/"course_resource"/"Group Project"/"libero-rsi-bench"
LEGACY = COURSE/"tools"/"agent_rsi"
ORIENT = "upright_horizontal_flip_of_public"
CATALOG = {"data":[{"id":cloud.MODEL,"name":cloud.MODEL_FAMILY,"input_modalities":["text","image"],
                    "effort":{"supported_levels":["low","high","max"]},"max_output_tokens":393216}]}


def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False),encoding="utf-8")
    return path


def png(width, height):
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))
    # Pixel red channel varies along X. Its right two columns are distinct from the left two.
    rgb = b"".join(b"\0"+b"".join(bytes((x*17,yi*23,41)) for x in range(width)) for yi in range(height))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">IIBBBBB",width,height,8,2,0,0,0))
            +chunk(b"IDAT",zlib.compress(rgb))+chunk(b"IEND",b""))


def fixture_response(obj=None, *, why="stop", text=None, reported=cloud.MODEL, fingerprint="backend-a"):
    content = json.dumps(obj) if obj is not None else text
    return {"model":reported,"system_fingerprint":fingerprint,"id":"fixture-id",
            "usage":{"prompt_tokens":10,"completion_tokens":15,"total_tokens":25,
                     "completion_tokens_details":{"reasoning_tokens":12}},
            "choices":[{"message":{"content":content,"reasoning_content":"PRIVATE-FIXTURE-MUST-NOT-PERSIST"},"finish_reason":why}]}


class PublicFixture:
    """Deterministic public method returns for an interface smoke. No simulation or scoring."""
    def __init__(self):
        self.held = None
        self.placed = {}
        self.drawer = False

    def locate(self, query, between=(), exclude=()):
        if query in ("alphabet soup","tomato sauce"):
            return None
        if query == "black bowl" and set(between) != {"id-plate","id-ramekin"}:
            return None
        return "id-"+query if query in policy.QUERIES else None

    def look_closer(self, query, exclude=()):
        new = "id-"+query
        return new if query in policy.PACKAGES and new not in exclude and self.held is None else None

    def pick(self, track_id, kind, approach_m=.055, lift_m=.032):
        if self.held is not None or track_id not in ("id-black bowl","id-alphabet soup","id-tomato sauce"):
            return False
        if kind != ("rim" if track_id == "id-black bowl" else "can"):
            return False
        self.held = track_id
        return True

    def place(self, track_id, container_id, avoid=(), reserve_slot=False, clearance_m=.032, drop_gap_m=.016):
        if self.held != track_id:
            return False
        self.held = None
        self.placed[track_id] = container_id
        return True

    def in_container(self, track_id, container_id):
        return self.placed.get(track_id) == container_id

    def holding(self, track_id=None):
        return self.held is not None and (track_id is None or track_id == self.held)

    def open_drawer(self, approach_m=.052, trial_m=.016, travel_m=.180, pull_steps=None):
        self.drawer = True
        return True


class PromptChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.bench = self.work/"bench"
        (self.bench/"protocol").mkdir(parents=True)
        # The actual shared manifest, and ONLY this one public file, is exposed to the seed.
        src = BENCH/"protocol"/"tasks_manifest.json"
        (self.bench/"protocol"/src.name).write_bytes(src.read_bytes())
        self.modules = {t:(HERE/("task_"+t+".py")).read_text(encoding="utf-8") for t in policy.TASKS}
        self.feedback = self.work/"feedback";self.feedback.mkdir()
        self.packet, self.edits = self.make_packet()
        self.packet_path = write(self.feedback/"feedback.json", self.packet)

    def make_packet(self):
        src = self.modules["goal"]
        parent = policy.checksum(policy.canonical_source(src).encode())
        (self.feedback/"task_goal.py").write_bytes(policy.canonical_source(src).encode())
        raw = png(6,3)
        name = "case1-before-wrist.png"
        (self.feedback/name).write_bytes(raw)
        asset = {"file":name,"camera":"wrist","step":13,"when":"before","width":6,"height":3,
                 "source_sha256":policy.checksum(b"raw-test-frame"),"sha256":policy.checksum(raw),"orientation":ORIENT}
        box = {"status":"attached","camera":"wrist","step":13,"file":name,"source_grid":"mirrored_public_rgb",
               "source_bbox_xyxy":[0,0,2,2],"bbox_xyxy":[4,0,6,2]}
        case = {"source_role":"development_probe","slot":"P01","images":[copy.deepcopy(asset)],
                "nearby_public_measurements":[{"step":21,"image_boxes":[box]}]}
        response = {"task":"goal","parent_sha256":parent,"hypothesis":"Test whether the requested travel changes.",
                    "expected_stage":"S4","edits":[{"old":"0.180","new":"0.185"}]}
        return ({"schema":"air5023-rsi-feedback-v2","feedback_scope":"development_probes_only","task":"goal",
                 "source_file":"task_goal.py","parent_sha256":parent,"per_probe":[{"source_role":"development_probe","slot":"P01"}],
                 "attachments":[asset],"examples":[case]}, response)

    def args(self, out, action, extra=(), *, fake_paid=False, replay=None):
        cli = ["--out",str(out),"--v1-tools",str(LEGACY)]
        if fake_paid:
            cli += ["--send","--key-file",str(self.work/"dummy-key-never-opened.txt")]
        if replay is not None:
            cli += ["--replay-response",str(write(self.work/(out.name+"-response.json"),replay))]
        cli += ["seed","--repo",str(self.bench)] if action == "seed" else ["patch","--feedback",str(self.packet_path)]
        return cloud.parser().parse_args(cli+list(extra))

    def fake_call(self, out, action, response, *, catalog=CATALOG, extra=()):
        calls = []
        def provider(url, key, legacy, payload=None):
            calls.append(url)
            if url == cloud.MODELS_ENDPOINT:
                self.assertIsNone(payload)
                self.assertFalse((out/"dispatch.json").exists())
                return catalog,"capabilities-id"
            self.assertEqual(url,cloud.ENDPOINT)
            body = json.loads(payload)
            self.assertTrue((out/"dispatch.json").is_file())
            self.assertEqual(cloud.json_file(out/"dispatch.json")["request_sha256"],policy.checksum(payload))
            self.assertEqual((body["model"],body["thinking"],body["reasoning_effort"],body["max_tokens"]),
                             (cloud.MODEL,{"type":"enabled"},"high",32768))
            self.assertEqual(body["response_format"],{"type":"json_object"})
            parts = body["messages"][1]["content"]
            if action == "patch":
                self.assertIn("6 x 3 pixels",parts[1]["text"])
                self.assertEqual(parts[2]["image_url"]["detail"],"original")
                self.assertEqual(base64.b64decode(parts[2]["image_url"]["url"].split(",",1)[1]),png(6,3))
            else:
                self.assertEqual(len(parts),1)
            if isinstance(response,Exception):
                raise response
            return response,"completion-id"
        # Even when exercising the production dispatch path, every transport call is replaced.
        self.calls = calls
        with patch.object(cloud,"provider_json",side_effect=provider):
            return cloud.run(self.args(out,action,extra,fake_paid=True))

    def test_seed_and_patch_share_a_public_interface(self):
        seed,imgs,source = cloud.seed_input(self.bench, LEGACY)
        feedback,probes,_ = cloud.patch_input(self.packet_path)
        self.assertEqual((imgs,source),([],None))
        self.assertEqual(set(seed["tasks"]),set(policy.TASKS))
        for name in cloud.interface():
            self.assertEqual(seed[name],feedback[name])
        self.assertEqual(len(probes),1)
        self.assertEqual(set(p.name for p in (self.bench/"protocol").iterdir()),{"tasks_manifest.json"})
        for text in self.modules.values():
            self.assertNotIn(text,json.dumps(seed,ensure_ascii=False))
        self.assertNotIn("parent_source",seed)
        self.assertNotIn("examples",seed)
        bad = self.bench/"protocol"/"tasks_manifest.json"
        bad.write_bytes(bad.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"manifest"):
            cloud.seed_input(self.bench,LEGACY)

    def test_advertised_signatures_match_real_skills(self):
        skills = next(n for n in ast.parse((HERE/"skills_v2.py").read_text(encoding="utf-8")).body
                      if isinstance(n,ast.ClassDef) and n.name=="Skills")
        actual = {n.name:n for n in skills.body if isinstance(n,ast.FunctionDef)}
        facade = next(n for n in ast.parse((HERE/"skill_interface.py").read_text(encoding="utf-8")).body
                      if isinstance(n,ast.ClassDef) and n.name=="SkillInterface")
        actual.update({n.name:n for n in facade.body if isinstance(n,ast.FunctionDef) and n.name=="last_status"})
        from feedback_v3 import NEW_API
        contract=dict(cloud.API,**NEW_API)
        placements=next(n for n in ast.parse((HERE/"placement_v3.py").read_text(encoding="utf-8")).body
                        if isinstance(n,ast.ClassDef) and n.name=="PlacementSkills")
        actual.update({n.name:n for n in placements.body if isinstance(n,ast.FunctionDef)})
        helper=next(n for n in ast.walk(ast.parse((HERE/"evolution_v3.py").read_text(encoding="utf-8")))
                    if isinstance(n,ast.FunctionDef) and n.name=="helper")
        actual["helper"]=helper
        self.assertEqual({s.split("(")[0] for s in contract},policy.SKILL_METHODS)
        for spelling in contract:
            call = ast.parse(spelling,mode="eval").body
            order = policy.METHODS[call.func.id][1]
            self.assertEqual(list(order),[a.arg for a in actual[call.func.id].args.args[1:]])
            self.assertEqual([k.arg for k in call.keywords],list(order[len(call.args):]))
            self.assertEqual([ast.literal_eval(k.value) for k in call.keywords],
                             [ast.literal_eval(v) for v in actual[call.func.id].args.defaults])

    def test_ast_queries_retry_counts_and_parameters(self):
        def check(lines):
            return policy.review("def run(api, skills, task_meta):\n"+ "\n".join("    "+s for s in lines)+"\n")
        check(["retries = 1","for turn in range(2):","    retries -= 1","    retries += 2",
               "return skills.holding() or skills.open_drawer(pull_steps=6)"])
        check(["options = skills.grasp_options('a1', 'can')","seen = skills.candidates('middle drawer handle')",
               "recent = skills.last_status()", "if len(options) and 'status' in recent:",
               "    return skills.pick('a1', 'can', grasp_rank=options[0]['rank'])",
               "return skills.look_closer('tomato sauce', side='left')"])
        for statement in ("return skills.locate('unlisted')","return skills.look_closer('plate')",
                          "return skills.locate('cabinet')","return skills.look_closer('alphabet soup', side='up')",
                          "return skills.pick('a1','can',grasp_rank=3)","return skills.pick('a1','can',grasp_rank=True)",
                          "return skills.pick('t','can',lift_m=.20)","return skills.open_drawer(pull_steps=3.0)",
                          "return skills.place('x','z',drop_gap_m=.008)", "retries *= 2","skills.held = True",
                          "return task_meta.get('instruction')","return api.get_obs()"):
            with self.subTest(statement=statement), self.assertRaises(ValueError):
                check(["retries = 1",statement])
        for init,update in (("x = []","x += []"),("if True:\n        x = 1","x += 1"),("x = 0","x += skills.holding()")):
            with self.subTest(init=init),self.assertRaises(ValueError):
                check([init,update])

    def test_captured_seed_can_drive_each_mock_instruction(self):
        out = self.work/"seed-replay"
        body = {"modules":self.modules,"diagnosis":"Offline schema fixture."}
        receipt = cloud.run(self.args(out,"seed",replay=fixture_response(body)))
        self.assertTrue(receipt["dry_run"])
        self.assertIsNone(receipt["identity_verified"])
        expected = {"spatial":{"id-black bowl":"id-plate"},"object":{"id-alphabet soup":"id-basket"},
                    "long":{"id-alphabet soup":"id-basket","id-tomato sauce":"id-basket"},"goal":{}}
        for task in policy.TASKS:
            stub = PublicFixture()
            result = policy.load_task((out/("task_"+task+".py")).read_bytes())(None,stub,{})
            self.assertTrue(result)
            self.assertEqual(stub.placed,expected[task])
            self.assertEqual(stub.drawer,task=="goal")
        self.assertFalse((out/"dispatch.json").exists())
        with self.assertRaisesRegex(ValueError,"physical"):
            cloud.seed_sources({"modules":dict(self.modules,goal="def run(api, skills, task_meta):\n    return True\n")})

    def test_optional_diagnosis_through_both_entry_points(self):
        for k,note in (("old",None),("new","A public measurement, with uncertainty.")):
            prop = dict(self.edits)
            if note is not None:prop["diagnosis"]=note
            policy.apply_edit(self.modules["goal"],prop,"goal")
            out = self.work/k
            receipt = cloud.run(self.args(out,"patch",replay=fixture_response(prop)))
            self.assertEqual(cloud.json_file(out/"patch.json").get("diagnosis"),note)
            self.assertEqual(receipt["generation_status"],"accepted")
        for note in ({}, "", "x"*601):
            with self.subTest(note=str(note)[:8]),self.assertRaises(ValueError):
                policy.apply_edit(self.modules["goal"],dict(self.edits,diagnosis=note),"goal")
        with self.assertRaises(ValueError):
            policy.apply_edit(self.modules["goal"],dict(self.edits,unrelated=True),"goal")

    def test_pixels_scope_and_provenance(self):
        _,imgs,_ = cloud.patch_input(self.packet_path)
        self.assertEqual(imgs[0][1],png(6,3))  # No second flip on the bytes sent.
        for change in ("wrong-bbox","wrong-step","wrong-src","wrong-size","unattached","no-scope","wrong-role",
                       "invalid-hash","foreign-field","foreign-summary","foreign-slot"):
            p = copy.deepcopy(self.packet)
            box = p["examples"][0]["nearby_public_measurements"][0]["image_boxes"][0]
            if change=="wrong-bbox":box["bbox_xyxy"]=[0,0,2,2]
            if change=="wrong-step":box["step"]=21
            if change=="wrong-src":box["source_bbox_xyxy"]=[-1,0,2,2]
            if change=="wrong-size":p["attachments"][0]["width"]=7
            if change=="unattached":box["status"]="unverified_source"
            if change=="no-scope":del p["feedback_scope"]
            if change=="wrong-role":p["examples"][0]["source_role"]="validation"
            if change=="invalid-hash":p["attachments"][0]["sha256"]="0"*64
            if change=="foreign-field":p["validation_outcomes"]=[True]
            if change=="foreign-summary":p["official_summary"]={"source_role":"validation","task":"goal","slots":1}
            if change=="foreign-slot":p["examples"][0]["slot"]="P09"
            with self.subTest(change=change),self.assertRaises(ValueError):
                cloud.patch_input(write(self.packet_path,p))

    def test_catalog_identity_and_backend_changes(self):
        seed_dir = self.work/"attested-seed"
        seed = self.fake_call(seed_dir,"seed",fixture_response({"modules":self.modules}))
        par = self.work/"attested-patch"
        prop = self.fake_call(par,"patch",fixture_response(self.edits,reported=cloud.RELEASE,fingerprint="backend-b"),
                              extra=("--seed-receipt",str(seed_dir/"receipt.json")))
        self.assertTrue(cloud.same_model_identity(seed,prop))
        self.assertEqual(prop["model_identity"]["explicit_revision"],cloud.RELEASE)
        self.assertTrue(prop["backend_fingerprint_changed_since_seed"])
        self.assertTrue(prop["identity_verified"])
        self.assertEqual(cloud.json_file(par/"request.json")["dispatch_protocol"],"before-chat-v1")
        self.assertFalse(cloud.same_model_identity({"returned_model":cloud.MODEL},{"returned_model":cloud.MODEL}))
        drift = {"data":[dict(CATALOG["data"][0],name="DeepSeek-V4.2-Flash")]}
        refused = self.work/"preflight-drift"
        with self.assertRaisesRegex(ValueError,"catalog"):
            self.fake_call(refused,"patch",fixture_response(self.edits),catalog=drift,
                           extra=("--seed-receipt",str(seed_dir/"receipt.json")))
        self.assertEqual(self.calls,[cloud.MODELS_ENDPOINT])
        self.assertFalse((refused/"dispatch.json").exists())
        self.assertTrue((refused/"catalog.json").exists())
        for row in (dict(id=cloud.MODEL),dict(CATALOG["data"][0],input_modalities=["text"]),
                    dict(CATALOG["data"][0],effort={"supported_levels":["low"]})):
            with self.subTest(row=row),self.assertRaises(ValueError):
                cloud.catalog_identity({"data":[row]},32768)

    def test_classify_returned_response_and_keep_usage_without_private_reasoning(self):
        invalid_code = {"modules":dict(self.modules,goal="def run(api, skills, task_meta):\n    import math\n")}
        for name,response,status,identity_verified in (
            ("limited",fixture_response(why="length"),"content_invalid",True),
            ("invalid-code",fixture_response(invalid_code),"content_invalid",True),
            ("incomplete-json",fixture_response(text='{"modules":'),"content_invalid",True),
            ("missing-text",fixture_response(),"content_invalid",True),
            ("aborted",fixture_response(why="aborted"),"provider_error",True),
            ("missing-tokens",dict(fixture_response({"modules":self.modules}),usage=None),"provider_error",True),
            ("receiving-other-model",fixture_response({"modules":self.modules},reported="deepseek-v4-pro"),"identity_error",False)):
            out=self.work/name
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.fake_call(out,"seed",response)
            done=cloud.json_file(out/"completion.json")
            self.assertEqual((done["generation_status"],done["identity_verified"]),(status,identity_verified))
            self.assertEqual(done["usage"],response["usage"])
            self.assertFalse((out/"receipt.json").exists())
            self.assertTrue((out/"dispatch.json").exists())
            self.assertEqual(self.calls,[cloud.MODELS_ENDPOINT,cloud.ENDPOINT])
            self.assertFalse(any(b"PRIVATE-FIXTURE" in p.read_bytes() for p in out.iterdir() if p.is_file()))

    def test_uncertain_delivery_can_be_distinguished_from_no_dispatch(self):
        out = self.work/"uncertain"
        with self.assertRaises(TimeoutError):
            self.fake_call(out,"seed",TimeoutError("synthetic connection loss after dispatch"))
        self.assertTrue((out/"dispatch.json").is_file())
        self.assertFalse((out/"completion.json").exists())
        self.assertEqual(self.calls,[cloud.MODELS_ENDPOINT,cloud.ENDPOINT])
        with self.assertRaises(FileExistsError):
            self.fake_call(out,"seed",fixture_response({"modules":self.modules}))
        self.assertEqual(self.calls,[])


if __name__ == "__main__":
    unittest.main(verbosity=2)
