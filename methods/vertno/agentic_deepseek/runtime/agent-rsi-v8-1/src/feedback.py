"""Join a call's entry, measured motion and return without guessing why the simulator stopped."""
from copy import deepcopy


def motion_sample(event):
    def mm(key):
        value=event.get(key)
        return round(1000*value,2) if isinstance(value,(float,int)) else None
    return {"phase":event.get("phase"),"step":event.get("step"),"status":event.get("status"),
            "target_world_m":event.get("goal_xyz"),"actual_world_m":event.get("eef_xyz"),
            "position_error_mm":mm("residual_m"),"rotation_error_rad":event.get("angle_rad"),
            "jaw_opening_mm":mm("opening_m"),"reason":event.get("reason")}


def failed_samples(events):
    return [motion_sample(e) for e in events if e.get("kind")=="motion_check"
            and e.get("status") not in ("arrived","ok")]


def install():
    import policy_v2
    from evidence_v2 import Recorder
    if getattr(Recorder,"_v81_complete_receipts",False):return
    old_finish=Recorder.finish
    def finish(self,official_success=None):
        active=getattr(self,"v7_active",None)
        if active:
            measured=self.pair[-1] if self.pair else {}
            self.save_event({"kind":"v7_terminal_close","operation":active["operation"],"call_id":active["call_id"],
                "arguments":deepcopy(active["arguments"]),"start_step":active["step"],"step":self.last_public_step,
                "macro_before":active["macro_before"],"macro_after":len(self.motions),"eef_xyz":measured.get("eef_pos"),
                "status":"environment_ended_before_tool_return","official_success":official_success,"tool_return":None})
            self.v7_active=None
        return old_finish(self,official_success)
    Recorder.finish=finish
    Recorder._v81_complete_receipts=True
    class Interface(policy_v2.SkillInterface):
        def _observe(self,event):
            if event.get("kind")=="motion_check":
                self.__dict__.setdefault("_v81_motions",[]).append(deepcopy(event))
            return super()._observe(event)
        def _finish(self,name,args,before,turns,result,error=None):
            sink=self._sink
            def received(event):
                if event.get("kind")=="skill_receipt":
                    samples=failed_samples(self.__dict__.get("_v81_motions",[]))
                    event={**event,"motion_residuals":samples}
                    self._last["motion_residuals"]=samples
                if sink:sink(event)
            self._sink=received
            try:return super()._finish(name,args,before,turns,result,error)
            finally:
                self._sink=sink
                self.__dict__["_v81_motions"]=[]
    policy_v2.SkillInterface=Interface
