"""Counterexamples for wrong-phase selection, blind probe feedback, and language routing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from policy_review_v2 import TASKS
from rsi_store_v2 import Ledger, preregister, select_next_task
from test_skills_v2 import task_for_instruction


DEV=[{"episode_id":f"d_{t}_{i}", "init_state_id":i, "task_key":t+"_t0"} for t in TASKS for i in range(25)]


class Scores:
    def __init__(self):
        self.success={}
        self.progress={}
        self.plan=preregister(DEV)
        self.state={"plan":self.plan,"champion_phase_by_task":{t:"base" for t in TASKS},
                    "champion_probe_by_task":{t:"base" for t in TASKS},"pool":{t:{"phase":"base"} for t in TASKS},"rounds":[]}

    def matched(self,phase,t,ids):
        n=self.success.get((phase,t,len(ids)),0)
        return [{"result":{"official":{"success_1_0x":i<n},
                           "process":{"progress_units":self.progress.get(t,0),"max_units":10 if t=="long" else 5}}}
                for i in range(len(ids))]

    def choose(self,focus=None):
        return select_next_task(self,self.state,focus)


class ScheduleTests(unittest.TestCase):
    def test_each_task_has_eight_and_sixteen_separate_starts(self):
        plan=preregister(DEV)
        all_seen=set()
        for task in TASKS:
            p=set(plan["probe"][task]);v=set(plan["validation"][task])
            self.assertEqual((len(p),len(v),len(p|v)),(8,16,24))
            self.assertFalse(all_seen & (p|v))
            all_seen |= p|v
        self.assertEqual(set(plan["baseline"]),set(plan["final"]))

    def test_low_scores_cooldown_and_fixed_tie_break(self):
        data=Scores()
        self.assertEqual(data.choose()["task"],"spatial")
        data.success["base","spatial",16]=2
        self.assertEqual(data.choose()["task"],"object")
        for t in TASKS:
            data.success["base",t,16]=4
        data.success["base","goal",16]=0
        data.state["rounds"]=[{"number":i,"task":"goal","decision":{"official":{"promoted":False},"exploration":{"retained":False}}} for i in (1,2)]
        self.assertNotEqual(data.choose()["task"],"goal")
        data.state["rounds"].append({"number":3,"task":"object","decision":{"official":{"promoted":False}}})
        self.assertEqual(data.choose()["task"],"goal")
        self.assertEqual(data.choose(["long"])["task"],"long")

    def test_mastery_uses_the_same_champion_module_across_both_halves(self):
        data=Scores()
        for t in TASKS:
            data.success["base",t,16]=16
            data.success["base",t,8]=8
        self.assertIsNone(data.choose()["task"])
        data.state["champion_probe_by_task"]["object"]="promoted-probe"
        data.success["promoted-probe","object",8]=6
        self.assertEqual(data.choose()["task"],"object")
        data.state["rounds"]=[{"number":10,"task":"goal"}]
        self.assertEqual(data.choose()["reason"],"resume_registered_round")

    def test_actual_sql_probe_reader_ignores_other_baseline_payloads(self):
        with TemporaryDirectory() as folder:
            db=Ledger(Path(folder))
            try:
                ids=preregister(DEV)["probe"]["object"]
                for slot,ep in enumerate(DEV):
                    t=ep["task_key"].removesuffix("_t0")
                    row=db.reserve("baseline",slot,ep,t,"mock","mock")
                    db.finish(row,{"public":"probe"})
                    if ep["episode_id"] not in ids:
                        db.db.execute("UPDATE trials SET result='unreadable sentinel' WHERE id=?",(row,))
                        db.db.commit()
                self.assertEqual(db.scored_count("baseline"),100)
                self.assertEqual([v["eid"] for v in db.matched("baseline","object",ids)],ids)
            finally:
                db.close()

    def test_public_language_dispatch_allows_natural_variation(self):
        samples={"goal":"Please slide the central drawer open.",
                 "object":"Put the ABC soup can into the basket.",
                 "long":"Place the tomato sauce and the alphabet soup together in the basket.",
                 "spatial":"Place the dark bowl between the dishes onto the platter."}
        for t,s in samples.items():self.assertEqual(task_for_instruction(s),t)
        for s in ("Close the top drawer.", "Move the blue bowl to the plate.",
                  "Take tomato and soup out of the basket.", "Put milk in the basket.", "Open it."):
            self.assertIsNone(task_for_instruction(s))

    def test_one_delivered_invalid_answer_costs_one_round_and_no_resets(self):
        from campaign_v2 import RejectedOutput, check_previous_send
        from deepseek_v2 import MODEL, MODEL_FAMILY, catalog_identity
        from gate_a_frames import save
        from rsi_engine_v2 import record_rejected
        with TemporaryDirectory() as folder:
            study=Path(folder)
            attempt=study/"proposals"/"round-01"/"send-001"
            save(attempt/"request.json",{"dispatch_protocol":"before-chat-v1"})
            self.assertIsNone(check_previous_send(attempt))
            save(attempt/"dispatch.json",{"purpose":"patch"})
            with self.assertRaisesRegex(ValueError,"dispatch"):
                check_previous_send(attempt)
            identity=catalog_identity({"data":[{"id":MODEL,"name":MODEL_FAMILY}]},32768)
            receipt={"schema":"air5023-v2-model-receipt","requested_model":MODEL,"purpose":"patch","dry_run":False,
                     "generation_status":"content_invalid","validation_error":"Unrecognized response fields",
                     "identity_verified":True,"model_identity":identity}
            completed=attempt/"completion.json"
            save(completed,receipt)
            with self.assertRaises(RejectedOutput):
                check_previous_send(attempt)
            ledger=Mock(dir=study)
            ledger.scored_count.return_value=100
            state={"env":{"backend":"libero"},"rounds":[],"frozen":None,"gate_b":{"passed":True},
                   "pool":{"object":{"version":"shared","phase":"baseline"}},"baseline_provenance":{"model_identity":identity}}
            with patch("rsi_engine_v2.select_next_task",return_value={"task":"object"}):
                first=record_rejected(ledger,state,"object",completed)
                self.assertEqual(record_rejected(ledger,state,"object",completed),first)
            self.assertEqual((len(state["rounds"]),first["resets"]),(1,0))
            ledger.reserve.assert_not_called()
            save(completed,{**receipt,"generation_status":"identity_error"})
            with self.assertRaisesRegex(ValueError,"identity"):
                check_previous_send(attempt)


if __name__=="__main__":
    unittest.main()
