"""Exercise the real V4 wire and round gates on a public-only offline fixture. No API or reset."""
import base64
from contextlib import closing
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent


class Checks(unittest.TestCase):
    def test_source_contract(self):
        from deepseek_v2 import API
        from feedback_v4 import ORIGINAL_NEW_API, SKILLS, EXTRA
        original = {**API, **ORIGINAL_NEW_API}
        self.assertEqual(set(SKILLS), set(original))
        self.assertEqual(len(SKILLS), 14)
        self.assertEqual({s.partition("(")[0] for s in SKILLS if SKILLS[s] != original[s]}, set(EXTRA))

    def test_eligible_real_physical_and_native_separately(self):
        from proposal_v4 import eligible
        for native, extended, step, expected in [(0, 0, 0, False), (0, 0, 1, True), (1, 1, 0, True), (0, 1, 0, True)]:
            self.assertEqual(eligible(dict(episodes=100,standard=native,extended=extended,one_physical_subgoal=step)), expected)

    def test_real_project_reasons(self):
        from reason_history import public_reason
        text = "no checked path to the requested survey view"
        self.assertEqual(public_reason(text), text)
        self.assertEqual(public_reason(text + ": dev_055 [0.2, -1.1]"), text)
        self.assertEqual(public_reason("this opaque case dev_055 at a2"), "dynamic_detail_omitted")

    def test_private_rows_forbidden(self):
        from feedback_v4 import public_actions
        with self.assertRaisesRegex(ValueError, "public phase"):
            public_actions(None, None, {}, "object", "r05v")

    def test_exact_seed_and_four_wire_contracts(self):
        self.assertEqual(set(wires), {"goal", "object", "spatial", "long"})
        for task, receipt in wires.items():
            self.assertEqual(receipt["contract_fields"], 14)
            self.assertEqual(receipt["probes"], 8)
            self.assertGreater(len(receipt["images"]), 0)

    def test_native_terminal_without_receipt(self):
        from feedback_v4 import action_evidence
        folder = fixture.parent / "drawer-r03-p04"
        native = json.loads((folder / "public-native.json").read_bytes())
        candidate = action_evidence(folder, {"result": {"official": native}})
        for actual, native_steps in ((probes["goal"][3], 103), (candidate, 99)):
            self.assertTrue(actual["native_success"])
            self.assertEqual(actual["macro_commands"], 8)
            self.assertEqual(actual["native_steps_taken"], native_steps)
            self.assertEqual(actual["physical_event_counts"]["drawer_motion"], 4)
            self.assertEqual(actual["completed_skill_receipts"], 0)

    def test_zero_and_unknown_remain_distinct(self):
        from feedback_v31 import COUNT_KEYS
        self.assertTrue(measurements)
        self.assertTrue(any(z.get("counts") == dict.fromkeys(COUNT_KEYS, 0) and z.get("seen_floor", "absent") is None for z in measurements))

    def test_revisit_has_public_counts_without_private_outcomes(self):
        self.assertEqual(history["previous_executed_round"], 5)
        candidate = history["candidate"]
        self.assertEqual(candidate["reason_counts_by_operation_and_status"]["observe_container"]["observation_gap"]["no checked path to the requested survey view"], 2)
        self.assertEqual(candidate["execution"]["completed_skill_receipts"], 37)
        self.assertNotIn("validation", json.dumps(history))

    def test_batch_gates_and_tamper(self):
        import batch_v4
        from campaign_v3 import save
        called = []
        def native(study, state, n):
            called.append(n)
            return "stop"
        with TemporaryDirectory() as tmp:
            study = Path(tmp)
            state = {"campaign_nonce":"trial-a", "rounds":[]}
            for n in range(1, 11):
                path = batch_v4.machine_file(study, n)
                save(path.parent / "audit.json",{"evidence":n})
                audit = batch_v4.digest(path.parent / "audit.json")
                row = {"number":n, "audit_sha256":audit, "request_sha":"example"}
                state["rounds"].append(row)
                save(path, dict(automation="preregistered machine review",campaign="trial-a",round=n,audit_sha256=audit,
                                request_sha="example",decision="continue"))
                self.assertEqual(batch_v4.install_gate(native)(study, state, n), "stop" if n in (5,10) else "continue")
            self.assertEqual(called,[5,10])
            state["rounds"][0]["request_sha"]="changed"
            with self.assertRaisesRegex(ValueError,"integrity gate"):
                batch_v4.install_gate(native)(study,state,1)


def rebuild(source):
    import campaign_v3 as campaign
    from feedback_v31 import export_feedback
    import feedback_v4 as f
    from feedback_v3 import wire
    from rsi_store_v2 import Ledger
    from evolution_v3 import canonical, sha
    from reason_history import with_reasons
    import public_history

    result, roster, counts = {}, {}, []
    fixtures = json.loads((source / "fixture.json").read_bytes())
    with TemporaryDirectory(dir=source.parent) as tmp:
        study = Path(tmp)
        shutil.copytree(source / "trials", study / "trials", copy_function=os.link)
        shutil.copyfile(source / "campaign.sqlite", study / "campaign.sqlite")
        campaign.save(study / "proposals/seed/prompt.json", {"tasks": fixtures["tasks"], "skills": f.SKILLS})
        with closing(Ledger(study)) as ledger:
            old = ledger.get_state()
            for task in fixtures["tasks"]:
                ref = old["pool"][task][-1]
                selected = campaign.public_rows(ledger, old, task, ref)
                src = fixtures["sources"][task]
                folder = study / "feedback/round-01"
                export_feedback(study,folder,task=task,parent=ref["bundle"],parent_sha=sha(src["task"]),source=src["task"],
                                rows=selected,baseline=True,contrast=True)
                body, images, parent = f.compact(folder / "feedback.json",src["helper"],{},[])
                text, payload = wire(body, images, 24576)
                parts = payload["messages"][-1]["content"]
                decoded = [sha(base64.b64decode(p["image_url"]["url"].split(",",1)[1],validate=True)) for p in parts if p["type"]=="image_url"]
                if (parent != src["task"] or body["seed_task"] != fixtures["tasks"][task] or body["skills"] != f.SKILLS
                        or parts[0]["text"] != canonical(body) or decoded != [sha(data) for _,data in images]
                        or any(p in text for p in ("dev_0", "test_id", "test_ood", '"validation"', '"against_champion"'))
                        or "previous_public_execution" in body):
                    raise ValueError("Public wire failed verification for " + task)
                result[task]={"wire_sha256":sha(canonical(payload)),"characters":len(text),"images":decoded,
                              "contract_fields":len(body["skills"]),"probes":len(body["feedback"]["probes"])}
                roster[task] = [r["execution"] for r in body["feedback"]["probes"]]
                if task == "object":
                    counts.extend(item for ex in body["feedback"]["cases"] for call in ex["measured_calls"] for item in call.get("branch_evidence",[]))
                # Only this temporary fixture uses a separate hypothetical first round per task.
                folder.rename(study / ("wire-first-" + task))
            sample = {"number":5, "task":"object","parent":old["pool"]["object"][0],"kind":"evaluated"}
            state = dict(old, rounds=[{"number":i,"task":"goal","kind":"rejected"} for i in range(1,5)]+[sample])
            ledger.save_state(state)
            task = "object"
            src = fixtures["sources"][task]
            folder = study / "feedback/round-06"
            export_feedback(study,folder,task=task,parent=sample["parent"]["bundle"],parent_sha=sha(src["task"]),source=src["task"],
                            rows=campaign.public_rows(ledger,state,task,sample["parent"]),baseline=True,contrast=True)
            body, images, _ = f.compact(folder / "feedback.json",src["helper"],{},[])
            hist = body["previous_public_execution"]
            repeat = sha(canonical(wire(body,images,24576)[1]))
    return result, roster, counts, hist, repeat


if __name__ == "__main__":
    release, fixture, output = (Path(s).resolve() for s in sys.argv[1:4])
    sys.path[:0] = [str(HERE), str(release / "layout/tools/agent_rsi_v2")]
    import feedback_v4
    feedback_v4.install()
    wires, probes, measurements, history, revisit_sha = rebuild(fixture)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"v4": result.testsRun,"skipped":len(result.skipped), "passed":result.wasSuccessful() and not result.skipped,
              "replay_tasks":len(wires),"wires":wires,"revisit_sha":revisit_sha,"drawer_P04":probes["goal"][3]}
    print(json.dumps(report),flush=True)
    if not report["passed"]:
        sys.exit(1)
    output.write_text(json.dumps(report,sort_keys=True), encoding="utf8")
