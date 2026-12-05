"""V3 regressions include historical public packets, signed round transitions and measured RGB-D."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from campaign_v3 import confirm_model
from deepseek_v2 import parse_object
from evolution_v3 import EMPTY_HELPER,TASKS,bind,candidate,canonical,choose_task,compare,load_bindings,save_bindings,sha
from feedback_v3 import compact,wire,short_call
from placement_v3 import matches_rim,agrees_with_visible_edge
from providers.grasp_geometry import Container
from providers.grasp_seed import grasp_seed
from round_gate_v3 import next_allowed,reset_allowed,verify_review

REPLAY=Path(os.environ.get("V3_REPLAY",str(Path(__file__).resolve().parents[2]/"course_cache/agent-rsi/v3-20261202/replay")))


class HistoricalBehavior(unittest.TestCase):
    def test_four_real_rejected_outputs_are_executable(self):
        for number in (2,7,8,10):
            with self.subTest(round=number):
                directory=REPLAY/f"round-{number:02d}"
                source=next(directory.glob("task_*.py"));task=source.stem.removeprefix("task_")
                reply=parse_object((directory/"answer.txt").read_text())
                parent={"task":source.read_text(),"helper":EMPTY_HELPER}
                changed,diff,note=candidate(parent,reply,task)
                self.assertNotEqual(changed,parent);self.assertTrue(diff);self.assertTrue(note["diagnosis"]);self.assertTrue(callable(bind(changed)))

    def test_wrong_hash_duplicate_span_ambiguous_envelope_and_unsafe_call(self):
        source="def run(api, skills, task_meta):\n    x = False\n    y = False\n    return x\n"
        base={"task":source,"helper":EMPTY_HELPER}
        good=dict(task="object",parent_sha256=sha(source),expected_stage="S3",hypothesis="reachable lift",
                  edits=[{"old":"return x","new":"return y"}])
        for bad in (dict(good,parent_sha256="1"*64),dict(good,edits=[{"old":"False","new":"True"}]),
                    {"reply":good,"type":"patch","task":"object"},dict(good,edits=[{"old":"return x","new":"return api.step()"}])):
            with self.subTest(bad=bad),self.assertRaises((ValueError,SyntaxError)):candidate(base,bad,"object")

    def test_helper_versions_dont_leak_across_tasks(self):
        main='def run(api, skills, task_meta):\n    return skills.helper("inspect")\n'
        common={t:{"task":main,"helper":EMPTY_HELPER} for t in TASKS}
        valid='def run(api, skills, task_meta):\n    return skills.holding()\n'
        request=dict(task="object",parent_sha256=sha(main),hypothesis="test grip before second transfer",expected_stage="S3",
                     edits=[],helper={"base_sha256":sha(EMPTY_HELPER),"source":valid})
        new,_,_=candidate(common["object"],request,"object")
        class Robot:
            def holding(self):return True
        self.assertTrue(bind(new)(None,Robot(),{}))
        with tempfile.TemporaryDirectory() as t:
            key=save_bindings(t,common);_,old=load_bindings(t,key)
            changed=dict(common,object=new);v=save_bindings(t,changed);_,out=load_bindings(t,v)
            self.assertEqual([k for k in TASKS if old[k]!=out[k]],["object"])
        with self.assertRaises(ValueError):candidate(common["object"],dict(request,helper={"use_sha256":sha(valid)}),"object")
        recursive=main
        with self.assertRaises(ValueError):candidate(common["object"],dict(request,helper={"base_sha256":sha(EMPTY_HELPER),"source":recursive}),"object")

    def test_real_multimodal_wire_and_box_coordinates(self):
        packet=REPLAY/"round-06/feedback.json"
        b,images,parent=compact(packet,EMPTY_HELPER,{},[]);prompt,payload=wire(b,images,24576)
        self.assertLessEqual(b["character_counts"]["non_source"],20000);self.assertGreaterEqual(b["character_counts"]["non_source"],8000)
        self.assertEqual((len(b["feedback"]["probes"]),len(b["feedback"]["cases"]),len(images)),(8,2,8))
        self.assertEqual(parent,b["parent_source"])
        self.assertEqual(payload["messages"][-1]["content"][0]["text"],prompt)
        self.assertEqual(sum(k["type"]=="image_url" for k in payload["messages"][-1]["content"]),8)
        attachment=b["feedback"]["attachments"][1];box=attachment["frames"][0]["boxes"][0]
        self.assertEqual((box["box_number"],box["id"]),(1,"w1"))
        self.assertEqual(box["bbox_xyxy"],[81,88,174,160]);self.assertEqual(box["annotated_bbox_xyxy"],[337,88,430,160])
        self.assertNotIn("dev_",prompt);self.assertNotIn("validation_aggregate_only",prompt)
        self.assertEqual(sha(dict(images)[attachment["file"]]),attachment["sha256"])

    def test_archived_unread_place_parameter_and_carry_failures_differ(self):
        data=json.loads((REPLAY/"branches.json").read_bytes())
        def last(phase,slot,op):
            return [short_call(c) for x in data if x["phase"]==phase and x["probe"]==slot for c in x["calls"] if c["operation"]==op][-1]
        for phase in ("r06p","r09p"):
            call=last(phase,"P02","place");self.assertEqual(call["macros_used"],0);self.assertIn("support surface",call["reason"])
        self.assertIn("without confirming",last("r03p","P05","place")["reason"]);self.assertIn("detour",last("r03p","P06","place")["reason"])
        close=last("baseline","P07","look_closer");place=last("baseline","P07","place")
        self.assertGreater(close["macros_used"],0);self.assertIn("footprint",place["reason"])
        # A live V3 branch logs exactly which parameters it reached before rejecting.
        from feedback_v2 import operation_receipt
        ex=operation_receipt({"operation":"place","placement_trace":[{"phase":"container_geometry","reason":"no support",
                              "reached":["container_geometry"],"unread":["reserve_slot","clearance_m","drop_gap_m"]}]})
        self.assertIn("reserve_slot",short_call(ex)["branch_evidence"][0]["unread"])

    def test_p02_actual_footprint_stage_counters(self):
        with np.load(REPLAY/"old-public-p02.npz") as d:
            args=(d["hull"],d["equations"],float(d["support"]),float(d["rim"]),d["equations"],d["floor_xy"])
            self.assertEqual(len(d["floor_xy"]),985)
            open_box=Container(*args,strict=True)
            _,visible=open_box.candidate_sites(float(d["radius"]))
            blocked=Container(*args,strict=True,obstructions_xy=d["obstructions_xy"])
            _,actual=blocked.candidate_sites(float(d["radius"]))
            self.assertEqual(visible["grid"],225);self.assertEqual(225-visible["edge"],49)
            self.assertEqual(visible["feasible"],2);self.assertEqual((actual["obstacle"],actual["feasible"]),(2,0))
            self.assertGreater(open_box.candidate_sites(.016)[1]["feasible"],visible["feasible"])
            self.assertEqual(actual["grid"],sum(v for k,v in actual.items() if k!="grid"))

    def test_multiview_rim_registration_is_metric(self):
        with np.load(REPLAY/"old-public-p02.npz") as data:
            hull=data["hull"];rim=(hull,data["equations"],float(data["rim"]))
            self.assertTrue(matches_rim(rim,rim));self.assertFalse(matches_rim(rim,(hull+.05,data["equations"],rim[2])))
            points=np.column_stack((np.repeat(hull,4,axis=0),np.full(len(hull)*4,rim[2])))
            self.assertTrue(agrees_with_visible_edge({"points":points},rim));self.assertFalse(agrees_with_visible_edge({"points":points+.08},rim))


class SecondBatchEvidence(unittest.TestCase):
    def test_stationary_subset_accepts_real_occlusions_and_rejects_motion(self):
        from surface_tracking import stationary_fragment
        from skills_v2 import approach_drift
        with np.load(REPLAY/"A-public-surfaces.npz") as d:
            for i in range(3):
                a,b,other=(d[k+"_"+str(i)] for k in ("old","new","other"))
                check=stationary_fragment(a,b,partial=True)
                self.assertIsNotNone(check)
                self.assertIsNone(stationary_fragment(a,other))
                self.assertIsNone(stationary_fragment(a,b+[.029,0,0],partial=True))
                self.assertIsNone(stationary_fragment(a,b+[0,0,.019],partial=True))
                self.assertIsNone(stationary_fragment(a,b[:15],partial=True))
            self.assertLess(approach_drift({"points":d["old_0"]},{"points":d["new_0"]},"can"),.001)

    def test_bowl_reassociation_requires_unique_unprotected_measured_object(self):
        from surface_tracking import bowl_fragment
        with np.load(REPLAY/"A-public-surfaces.npz") as d:
            a,b=d["old_1"],d["new_1"]
            good={"label":"small dipping bowl","id":"new","points":b}
            bad=dict(good,id="neighbor",points=d["other_1"]);plate=dict(good,label="plate",id="plate")
            self.assertEqual(bowl_fragment(a,[good,bad,plate],set())[0]["id"],"new")
            self.assertIsNone(bowl_fragment(a,[good,dict(good,id="conflict")],set()))
            self.assertIsNone(bowl_fragment(a,[good,plate],{"new"}))

    def test_projected_basket_requires_observed_spread_rim_lower_walls_and_floor(self):
        from placement_v3 import depth_supported_basin
        from scipy.spatial import ConvexHull
        line=np.linspace(-.08,.08,50);up=np.full_like(line,.08);levels=[]
        edge=np.vstack([np.column_stack((line,up)),np.column_stack((line,-up)),np.column_stack((up,line)),np.column_stack((-up,line))])
        for z in np.linspace(.12,.23,20):levels.append(np.column_stack((edge,np.full(len(edge),z))))
        wall=np.vstack(levels);h=ConvexHull(edge);rim=(edge[h.vertices],h.equations,.23)
        xx,yy=np.meshgrid(np.linspace(-.055,.055,26),np.linspace(-.055,.055,26));floor=np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,.128)))
        eye=np.array([0,0,.50]);cloud=np.vstack((wall,floor));fixed={"points":wall}
        self.assertIsNotNone(depth_supported_basin(fixed,cloud,eye,rim))
        self.assertIsNone(depth_supported_basin(fixed,floor,eye,rim))
        self.assertIsNone(depth_supported_basin(fixed,np.vstack((wall,floor+[0,0,.065])),eye,rim))
        self.assertIsNone(depth_supported_basin(fixed,cloud,np.array([0,0,.11]),rim))


def scores(steps,official=()):
    return [{"eid":str(i),"status":"scored","result":{"official":{"success_1_0x":i in official},
             "process":{"prefix_by_target":{"a":s},"issues":[],"provider_errors":[]}}} for i,s in enumerate(steps)]


class EvolutionControls(unittest.TestCase):
    def test_positive_signals_must_survive_paired_validation(self):
        p0=scores([2]*8);v0=scores([2]*16);p1=scores([3]+[2]*7)
        self.assertFalse(compare(p0,p1,v0,scores([3]+[2]*15))["promoted"])
        self.assertTrue(compare(p0,p1,v0,scores([3,3]+[2]*14))["promoted"])
        self.assertFalse(compare(p0,p0,v0,scores([3,3]+[2]*14))["promoted"])
        self.assertFalse(compare(p0,p1,scores([4]+[2]*15),scores([3]*4+[2]*12))["promoted"])
        self.assertFalse(compare(p0,p1,scores([2]*16,(0,)),scores([3]*16,(1,2)))["promoted"])
        self.assertTrue(compare(p0,p0,v0,scores([2]*16,(1,)))["promoted"])
        self.assertFalse(compare(p0,scores([2]*8),v0,v0)["retained"])

    def test_all_tasks_receive_two_rounds_before_public_flexible_slots(self):
        rounds=[];pub={t:scores([2]*8) for t in TASKS};pub["long"]=scores([4]*8)
        for _ in range(10):
            task=choose_task(rounds,pub);rounds.append({"task":task})
        self.assertEqual([r["task"] for r in rounds[:8]],["object","spatial","goal","long"]*2)
        self.assertEqual(rounds[8]["task"],"long");self.assertEqual(max(sum(x["task"]==t for x in rounds) for t in TASKS),3)
        self.assertIsNone(choose_task(rounds,pub))
        self.assertNotEqual(grasp_seed("x","a",0),grasp_seed("x","a",1));self.assertNotEqual(grasp_seed("y","a",0),grasp_seed("x","a",0))

    def test_rejected_round_must_have_an_authentic_bound_review_even_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);root=p/"reviews/round-01";root.mkdir(parents=True);(p/"locks").mkdir()
            priv=p/"key";public=p/"locks/reviewer-public.pem"
            subprocess.run(["openssl","genrsa","-out",str(priv),"2048"],check=True,capture_output=True)
            subprocess.run(["openssl","rsa","-in",str(priv),"-pubout","-out",str(public)],check=True,capture_output=True)
            import base64
            brief=b'{"rejected":true}';(root/"audit.json").write_bytes(brief);digest=sha(brief)
            state={"schema":"air5023-v3","rounds":[{"number":1,"audit_sha256":digest}],"reviewer_key_sha":sha(public.read_bytes()),"campaign_nonce":"X","gemini_thread":"G"}
            with self.assertRaises((OSError,ValueError)):next_allowed(p,state)
            with self.assertRaises((OSError,ValueError)):reset_allowed(p,state,"r02p")
            body={"campaign":"X","round":1,"audit_sha256":digest,"decision":"continue",
                  "gemini":{"threadId":"G","createdBy":"agent","status":"completed","runId":"R","itemId":"I","text":digest+"\ndecision=continue"}}
            sig=subprocess.run(["openssl","dgst","-sha256","-sign",str(priv)],input=canonical(body).encode(),capture_output=True,check=True).stdout
            packet={"attestation":body,"signature_b64":base64.b64encode(sig).decode()}
            (root/"signed.json").write_text(canonical(packet));next_allowed(p,json.loads(canonical(state)))
            state["active"]={"number":2};reset_allowed(p,state,"r02p")
            with self.assertRaises(ValueError):reset_allowed(p,state,"r03p")
            body["decision"]="stop";(root/"signed.json").write_text(canonical(packet))
            with self.assertRaises(ValueError):verify_review(p,state,1)
            (root/"audit.json").write_bytes(b"x")
            with self.assertRaises(ValueError):verify_review(p,state,1)
