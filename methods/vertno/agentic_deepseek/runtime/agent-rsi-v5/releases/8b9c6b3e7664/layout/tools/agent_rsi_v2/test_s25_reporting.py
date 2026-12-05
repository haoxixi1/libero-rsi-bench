"""Censor only an unobservable post-release stage at an official successful stop."""
import unittest
from physical_milestones import terminal_censoring, supported_detachment


class OfficialStop(unittest.TestCase):
    def test_native_success_is_separate_from_s5(self):
        states={"stages":{"black bowl":{"S5":"UNKNOWN"}}}
        official={"success_1_5x":True,"steps_taken":95}
        self.assertEqual(terminal_censoring(official,states,[])[0]["terminal_step"],95)
        self.assertFalse(terminal_censoring(dict(official,success_1_5x=False),states,[]))
        self.assertFalse(terminal_censoring(official,{"stages":{"black bowl":{"S5":"PASS"}}},[]))
        self.assertFalse(terminal_censoring(official,{"stages":{"black bowl":{"S5":"FAIL"}}},[]))
        self.assertFalse(terminal_censoring(official,states,[{"kind":"settled","step":90,"query":"black bowl"}]))
        self.assertEqual(states["stages"]["black bowl"]["S5"],"UNKNOWN")

    def test_independent_detachment_requires_matching_post_release_observations(self):
        identity={"query":"black bowl","track_id":"b","container_id":"p"}
        release=dict(identity,step=10,opening_before_m=.021,opening_after_m=.074)
        earlier={"xyz":[0.,0.,.06],"local_floor":True,"bottom_interval":[.032,.038],"support_z":.035,"step":12}
        event=dict(identity,kind="settled",step=17,release_step=10,prior_support_sample=earlier,
                   object_xyz=[.003,0.,.061],release_eef_xyz=[0.,0.,.08],retreat_eef_xyz=[0.,0.,.123],
                   release_object_xyz=[0.,0.,.067],container_support_z=.035,gripper_opening_m=.075,
                   object_bottom_interval_z=[.033,.039],local_support_visible=True,same_id=True,released=True)
        self.assertEqual(supported_detachment(event,release)["resting_steps"],[12,17])
        for change in ({"track_id":"a"},{"release_step":9},{"retreat_eef_xyz":[0.,0.,.09]},
                       {"step":12},{"local_support_visible":False},{"object_xyz":[.03,0.,.064]},
                       {"prior_support_sample":None},{"gripper_opening_m":.061}):
            self.assertIsNone(supported_detachment(dict(event,**change),release))
        self.assertIsNone(supported_detachment(event,None))

    def test_freeze_reports_full_limited_and_ineligible_without_promoting_strict_metrics(self):
        from copy import deepcopy
        from study_freeze import decide
        from preflight_lock import STARTS
        from process_eval import TARGETS
        checks={"gpu":True,"object_core":True,"long_core":False}
        rows={}
        for task,starts in STARTS.items():
            for eid in starts:
                rows[eid]={"native":{"episode_id":eid,"split":"dev","task_key":task+"_t0","steps_taken":100,
                                      "success_1_0x":False,"success_1_5x":False,"macro_turns":1},
                           "macro_steps":[0],"prefix":{q:0 for q in TARGETS[task]},
                           "issues":[],"provider_errors":[],"error":None,"terminal_censoring":[],
                           "supported_detachments":[],"result_sha256":"0"*64,"commands_sha256":"a"*64}
        rows["dev_051"]["prefix"]["middle drawer handle"]=4
        self.assertEqual(decide(checks,rows)["tier"],"C")
        rows["dev_051"]["native"].update(success_1_0x=True,success_1_5x=True)
        limited=decide(checks,rows)
        self.assertEqual(limited["tier"],"B")
        self.assertFalse(limited["strict_passed"])
        self.assertEqual(limited["missing_visual_checks"],["long_core"])
        self.assertEqual(limited["supported_release"],[])
        self.assertEqual(decide(dict(checks,gpu=False),rows)["tier"],"C")
        dangerous=deepcopy(rows);dangerous["dev_003"]["issues"]=["unsafe_release"]
        self.assertEqual(decide(checks,dangerous)["tier"],"C")
        just_official=deepcopy(rows);just_official["dev_051"]["prefix"]["middle drawer handle"]=2
        self.assertEqual(decide(checks,just_official)["tier"],"C")
        rows["dev_003"]["prefix"]["black bowl"]=5
        self.assertEqual(decide(dict(checks,long_core=True),rows)["tier"],"A")
        with self.assertRaises(ValueError):decide(checks,{k:v for k,v in rows.items() if k!="dev_078"})
