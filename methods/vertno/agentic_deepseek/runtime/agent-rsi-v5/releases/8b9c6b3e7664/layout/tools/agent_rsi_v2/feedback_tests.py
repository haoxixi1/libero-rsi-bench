"""Unit tests plus an explicit read-only replay against the registered r08p traces in a V4 backup."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "agent_rsi_v4"), str(HERE.parent / "agent_rsi_v3")]
from feedback_evidence import describe, survey_counts, SURVEY_REGISTER, SURVEY_ROUTE
from feedback_v5 import failure_pair, PublicFailureRecorder, public_records
from rsi_store_v2 import Ledger


def receipt(step, op="observe_container", reason=SURVEY_REGISTER):
    return {"kind":"skill_receipt", "operation":op, "status":"observation_gap", "reason":reason,
            "start_step":0, "end_step":step, "step":step, "macro_before":0, "macro_after":1}


class FeedbackTests(unittest.TestCase):
    def test_zero_unknown_and_route_are_distinct(self):
        survey = receipt(10)
        view = {"kind":"camera_candidates", "source_camera":"wrist", "source_step":10, "boxes":[]}
        self.assertEqual(describe([survey])["basket_surveys"][0]["result"], "registration_failed_candidate_evidence_unknown")
        self.assertEqual(describe([view, survey])["basket_surveys"][0]["result"], "wrist_zero_processed_basket_candidates")
        seen = dict(view, boxes=[{"label":"basket"}])
        self.assertEqual(describe([seen,survey])["basket_surveys"][0]["result"], "wrist_candidate_present_registration_failed")
        self.assertEqual(describe([view,receipt(10,reason=SURVEY_ROUTE)])["basket_surveys"][0]["result"], "view_route_rejected")

    def test_negative_counts_and_unmeasured_physics(self):
        row = describe([{"kind":"placement_trace","step":8,"counts":{"support":49,"edge":176,"feasible":0},
                         "unread":["drop_gap_m","clearance_m"]},
                        {"kind":"lift","step":8,"eef_before_xyz":[0,0,0.1],"eef_after_xyz":[0,0,.15]}])
        self.assertEqual(row["placement_checks"][0]["counts"]["rejected_insufficient_support"],49)
        self.assertEqual(row["placement_checks"][0]["counts"]["feasible_single_payload"],0)
        self.assertEqual(row["placement_checks"][0]["parameters_not_read"],["clearance_m","drop_gap_m"])
        self.assertEqual(row["verified_or_attempted_lifts"][0]["hand_rise_mm"],50)
        self.assertIsNone(row["verified_or_attempted_lifts"][0]["object_rise_mm"])

    def test_unresolved_grounding_and_not_yet_requested_product(self):
        ambiguous = dict(receipt(12,op="rank_between"), status="ok",result={"status":"ambiguous"})
        data = describe([ambiguous], "long")
        self.assertEqual(data["first_failed_tool"], {"operation":"rank_between","step":12})
        self.assertEqual(data["package_inspections"]["tomato sauce"]["completed_inspection_calls"],0)
        accepted = dict(ambiguous,result={"status":"accepted"})
        self.assertIsNone(describe([accepted])["first_failed_tool"])

    def test_blind_and_unregistered_sources_rejected_before_access(self):
        with self.assertRaisesRegex(ValueError,"public probe phase"):
            public_records(None,None,None,"long","r08v")
        with TemporaryDirectory() as td:
            study = Path(td)
            with closing(Ledger(study)) as db:
                db.save_state({"plan":{"probe":{"long":["visible"]}}})
                db.reserve("baseline",0,{"episode_id":"elsewhere"},"long","m","b",False)
                self.assertFalse(PublicFailureRecorder(study/"trials"/"1").capture_failure)
            class EmptyLedger:
                def matched(self, *args):return []
            with self.assertRaisesRegex(ValueError,"eight registered"):
                public_records(None,EmptyLedger(),{"plan":{"probe":{"long":[]}}},"long","baseline")

    def test_first_failure_kept_when_later_steps_replace_terminal_image(self):
        import numpy as np
        with TemporaryDirectory() as td:
            study=Path(td)
            with closing(Ledger(study)) as db:
                db.save_state({"plan":{"probe":{"long":["public"]}}})
                ident=db.reserve("r01p",0,{"episode_id":"public"},"long","m","b",False)
            rec=PublicFailureRecorder(study/"trials"/str(ident))
            for step in (0,22,119,127):
                image=np.full((4,4,3),step,dtype=np.uint8)
                rec.frame({"step":step,"images":{"agentview":image,"wrist":image}})
                if step in (22,119):
                    rec.save_event(receipt(step))
            result=rec.finish(False)
            self.assertIn(22,[f["step"] for f in result.values()])
            self.assertEqual(rec.first_failed_step,22)


def r08_replay(archive):
    """Extract the ledger and only the eight confirmed public rows/PNG pairs, verify hashes before decoding."""
    with TemporaryDirectory() as work, tarfile.open(archive) as src:
        root=Path(work).resolve()
        prefix="runs/formal-v3/"
        (root/"campaign.sqlite").write_bytes(src.extractfile(prefix+"campaign.sqlite").read())
        with closing(Ledger(root,readonly=True)) as ledger:
            state=ledger.get_state()
            rows=ledger.matched("r08p","long",state["plan"]["probe"]["long"])
            if len(rows)!=8 or any(r["phase"]!="r08p" or r["task"]!="long" or r["status"]!="scored" for r in rows):
                raise ValueError("Missing the eight public R8 traces")
            for row in rows:
                folder = root/"trials"/str(row["id"])
                folder.mkdir(parents=True)
                rel=folder.relative_to(root).as_posix()+"/measurements.jsonl"
                (root/rel).write_bytes(src.extractfile(prefix+rel).read())
            facts=public_records(root,ledger,state,"long","r08p")
            counts=survey_counts([f[1] for f in facts])
            expected={"view_route_rejected":1, "wrist_candidate_present_registration_failed":1,
                      "wrist_zero_processed_basket_candidates":9}
            assert counts==expected, counts
            pictured=[f for f in facts if f[3] is not None]
            assert [r[0] for r in pictured] == ["P06"]
            record=pictured[0]
            assert record[1]["first_failed_tool"]=={"operation":"observe_container","step":22}
            tag, frame=record[3]
            for cam in ("agentview","wrist"):
                rel=(record[2]/tag/(cam+".png")).relative_to(root)
                assert frame["views"][cam] == rel.as_posix()
                (root/rel).parent.mkdir(parents=True,exist_ok=True)
                (root/rel).write_bytes(src.extractfile(prefix+rel.as_posix()).read())
            assets,imgs=failure_pair(root,root,record,"previous_candidate")
            assert [a["step"] for a in assets]==[22,22]
            assert len(imgs)==2
            return {"public_trials":len(facts),"survey_results":counts,
                    "observed_first_failure_images":[{"slot":record[0],"step":22,"camera":a["camera"],
                                                     "source_sha256":a["source_sha256"]} for a in assets]}


def public_wire_replay(source):
    """Rebuild and serialize cloud requests from the versioned public-only qualification fixture."""
    import base64
    from hashlib import sha256
    sys.path.append(str(HERE.parents[1] / "course_resource/Group Project/libero-rsi-bench"))
    import runtime_v5
    _, docs = runtime_v5.install()
    from campaign_v3 import public_rows
    from proposal_v4 import compact, export_feedback
    from evolution_v3 import sha
    from feedback_v3 import wire
    fixture = json.loads((source / "fixture.json").read_bytes())
    verified = {}
    with TemporaryDirectory() as td:
        study = Path(td)
        shutil.copytree(source / "trials", study / "trials")
        shutil.copyfile(source / "campaign.sqlite", study / "campaign.sqlite")
        seed = study/"proposals/seed/prompt.json"
        seed.parent.mkdir(parents=True)
        seed.write_text(json.dumps({"tasks":fixture["tasks"], "skills":docs}))
        with closing(Ledger(study)) as ledger:
            state=ledger.get_state()
            for task in fixture["tasks"]:
                ref=state["pool"][task][-1]
                module=fixture["sources"][task]
                folder=study/"feedback/round-01"
                export_feedback(study,folder,task=task,parent=ref["bundle"],parent_sha=sha(module["task"]),source=module["task"],
                                rows=public_rows(ledger,state,task,ref),baseline=True,contrast=True)
                body,images,_=compact(folder/"feedback.json",module["helper"],{},[])
                text,payload=wire(body,images,24576)
                parts=payload["messages"][-1]["content"]
                sent=[base64.b64decode(part["image_url"]["url"].split(",",1)[1],validate=True) for part in parts if part["type"]=="image_url"]
                assert sent==[data for _,data in images] and len(sent)<=8 and body["skills"]==docs
                assert all(term not in text for term in ('dev_0','"validation"','test_ood','"against_champion"'))
                verified[task]={"character_count":len(text), "images":len(sent), "shared_tools":len(docs),
                                "sha256":sha256(text.encode()).hexdigest()}
                folder.rename(study/("wire-" + task))
    return verified


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--r08-archive":
        print(json.dumps(r08_replay(Path(sys.argv[2])),indent=2))
    elif len(sys.argv)==3 and sys.argv[1]=="--public-fixture":
        print(json.dumps(public_wire_replay(Path(sys.argv[2])),indent=2))
    else:
        unittest.main()
