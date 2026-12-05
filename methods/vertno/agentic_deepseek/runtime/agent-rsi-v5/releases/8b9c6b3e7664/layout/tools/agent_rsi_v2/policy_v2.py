"""Course-compatible Agent + RSI entry point for the four public LIBERO instructions."""
from importlib import import_module
import re
from harness.policy_protocol import ImperativePolicyBase

if __package__:
    from .skills_v2 import Skills
    from .skill_interface import SkillInterface
    from .providers.vision import VisionClient
else:
    from skills_v2 import Skills
    from skill_interface import SkillInterface
    from providers.vision import VisionClient


def task_for_instruction(instruction):
    """Dispatch a public instruction to a module. An ambiguous or contradictory goal stays unresolved."""
    text=" ".join(re.findall(r"[a-z]+",str(instruction).casefold()))
    words=set(text.split())
    if words & {"not","never","except","instead","don"}:
        return None
    if "drawer" in words:
        if ("basket" not in words and words & {"open","pull","slide","draw"}
                and words & {"middle","center","central","centre"} and not words & {"close","shut","top","bottom","upper","lower"}):
            return "goal"
        return None
    if words & {"bowl","dish"} and words & {"plate","platter"}:
        if words & {"black","dark","between"} and not words & {"basket","soup","tomato","red","blue","white"}:
            return "spatial"
        return None
    if "basket" in words and words & {"alphabet","abc","soup"} and "milk" not in words:
        if re.search(r"\b(?:from|out of) (?:the |a )?basket\b",text):
            return None
        return "long" if "tomato" in words else "object"
    return None


class Policy(ImperativePolicyBase):
    family="agentic"
    control_mode="macro_target_eef"

    def __init__(self,task_modules=None,observer=None,vision=None,grasps=None,ik=None):
        super().__init__()
        prefix=(__package__+".") if __package__ else ""
        defaults={q:import_module(prefix+"task_"+q).run for q in ("spatial","object","goal","long")}
        if task_modules:
            for key,entry in task_modules.items():
                if key not in defaults:raise ValueError("Unsupported task module "+str(key))
                defaults[key]=entry if callable(entry) else entry.run
        self.modules=defaults
        self.observer=observer
        self.vision=vision if vision is not None else VisionClient()
        self.grasps,self.ik=grasps,ik

    def run_episode(self,api,task_meta):
        obs=api.get_obs()
        task=task_for_instruction(task_meta.get("instruction") or obs.get("instruction",""))
        if task is None:return
        public={k:task_meta[k] for k in ("instruction","standard_steps","extended_steps","max_macro_turns","control_mode") if k in task_meta}
        skills=Skills(api,public,task,self.vision,self.grasps,self.observer,self.ik)
        try:self.vision.reset()
        except Exception as exc:
            skills._event("provider_error",provider="vision_reset",message=str(exc))
            raise
        # Untrusted task edits get no robot object or file/observation handles. All actuations
        # and process measurements can only occur inside frozen Skills methods.
        return self.modules[task](None,SkillInterface(skills),public)

