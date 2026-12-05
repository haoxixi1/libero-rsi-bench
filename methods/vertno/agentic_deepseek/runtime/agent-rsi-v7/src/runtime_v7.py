"""Public tool instrumentation, shared by fixed Agent and RSI."""
from copy import deepcopy
from inspect import signature
from pathlib import Path


def install():
    import policy_v2
    import skill_interface
    from evidence_v2 import Recorder, snapshot
    if getattr(Recorder, "_v7", False):
        return
    Recorder._v7 = True
    original_event = Recorder.save_event
    original_finish = Recorder.finish

    def save_event(self, event):
        if event.get("kind") == "v7_call_begin":
            self.v7_active = dict(event)
        active = getattr(self, "v7_active", None)
        if active is not None:
            event = {**event, "call_id": active["call_id"]}
        original_event(self, event)
        if active and self.folder and self.pair and event.get("step") == self.pair[-1].get("step"):
            important = event.get("kind") == "carry_obstacle_witness" or (
                event.get("kind") == "motion_check" and event.get("status") in ("blocked","rejected"))
            if important:
                frames = getattr(self, "v7_frames", {})
                # At most one frame each for first collision and first rejected motion.
                frames.setdefault(event["kind"], (event["step"], active["call_id"], self.pair[-1]))
                self.v7_frames = frames
        if event.get("kind") == "skill_receipt":
            self.v7_active = None

    def finish(self, official_success=None):
        active = getattr(self,"v7_active",None)
        if active:
            measured = self.pair[-1] if self.pair else {}
            original_event(self, {"kind":"v7_terminal_close", "operation":active["operation"],
                "call_id":active["call_id"], "start_step":active["step"], "step":self.last_public_step,
                "macro_before":active["macro_before"], "macro_after":len(self.motions),
                "eef_xyz":measured.get("eef_pos"),"official_success":official_success,
                "status":"environment_ended_before_tool_return","tool_return":None})
        frames = original_finish(self, official_success)
        if self.folder:
            for reason,(step,call,obs) in getattr(self,"v7_frames",{}).items():
                tag="event-"+reason
                dest=self.folder/tag
                hashes=snapshot(dest,obs)
                frames[tag]={"step":step,"call_id":call,"reason":reason,"artifact_sha256":hashes,
                    "views":{cam:(dest/(cam+".png")).relative_to(self.folder.parent.parent).as_posix()
                             for cam in ("agentview","wrist") if (dest/(cam+".png")).is_file()}}
        return frames

    class Interface(policy_v2.SkillInterface):
        def _observe(self,event):
            if event.get("kind") in ("carry_obstacle_witness","v7_survey","v7_place_options","v7_carry_resume","v7_drawer_trial","observation_gap","placement_trace","drawer_motion","grip_recovery"):
                self.__dict__.setdefault("_v7_evidence",[]).append(deepcopy(event))
            return super()._observe(event)
        def _finish(self,name,args,before,turns,result,error=None):
            sink=self._sink
            def receive(event):
                if event.get("kind")=="skill_receipt":
                    facts=self.__dict__.get("_v7_evidence",[])
                    reduced=[]
                    for f in facts[-9:]:
                        reduced.append({k:v for k,v in f.items() if k in ("kind","step","reason","phase","fraction",
                            "points","reached","unread","requested_side","moved","floor_confirmed","new_registered_view",
                            "feasible_cells","distinct_sites","reachable_options","goal_xyz","start_xyz","verified")})
                    extra={"call_id":self._v7_index,"evidence":reduced,
                           "tool_return":deepcopy(result),"command_issued":self._skills.turns>turns}
                    self._last.update(extra)
                    event={**event,**extra}
                if sink:sink(event)
            self._sink=receive
            try:super()._finish(name,args,before,turns,result,error)
            finally:self._sink=sink
        def __getattr__(self,name):
            original = super().__getattr__(name)
            def act(*args, **kw):
                self._v7_index = self.__dict__.get("_v7_index",0)+1
                self._v7_evidence=[]
                op=getattr(self._skills,name)
                arguments=dict(signature(op).bind(*args,**kw).arguments)
                if self._sink is not None:
                    self._sink({"kind":"v7_call_begin","call_id":self._v7_index,"operation":name,
                        "step":int(self._skills.obs["step"]),"macro_before":int(self._skills.turns),
                        "arguments":deepcopy(arguments)})
                return original(*args,**kw)
            return act
    Recorder.save_event=save_event
    Recorder.finish=finish
    policy_v2.SkillInterface=Interface
    try:
        import skills_v7
    except ModuleNotFoundError as exc:
        if exc.name != "skills_v7": raise
    else:
        skills_v7.install()
