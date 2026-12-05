"""Keep public camera evidence for an unresolved development-stage observation."""
import json
import re
from hashlib import sha256
from threading import RLock
from copy import deepcopy
from pathlib import Path

from process_eval import ALIASES, PASS, TARGETS, UNKNOWN, vector


class FailureTimeline:
    """Associate public stage failures with later positive observations, in event order."""
    def __init__(self):
        self.incidents = []
        self.open = []
        self.stage_records = {}

    def update(self, observer, event, index):
        label = str(event.get("query", "")).lower().strip()
        query = ALIASES.get(label, label)
        kind, step = event.get("kind"), event.get("step")
        chain = observer.chains.get(query)
        passed = 0
        if chain and event.get("track_id") == chain["track_id"]:
            for stage, record in chain["stages"].items():
                key = (query, stage)
                if self.stage_records.get(key) is not record:
                    self.stage_records[key] = record
                    if (record == {"state": PASS, "step": step, "kind": kind}
                            and int(stage) <= chain["current"]):
                        passed = max(passed, int(stage))
        # The group only scores the task target. A prerequisite such as the basket can
        # independently become visible later through the frozen skill's identity event.
        ids = event.get("candidate_ids")
        dependency_seen = (not chain and kind == "identity" and bool(event.get("track_id"))
                           and isinstance(ids, (list, tuple)) and ids.count(event["track_id"]) == 1
                           and vector(event.get("center_xyz"), 3) is not None)
        remaining = []
        for issue in self.open:
            if issue["query"] == query and (issue["stage"] <= passed or dependency_seen):
                issue["resolved_by"] = "dependency_identified" if dependency_seen else "later_stage_pass"
            else:
                remaining.append(issue)
        self.open = remaining
        for failure in observer.failed[len(self.incidents):]:
            issue = dict(failure, event_index=index)
            if event.get("expected_stage") in ("S1", "S2", "S3", "S4", "S5"):
                issue["expected_stage"] = event["expected_stage"]
            self.incidents.append(issue)
            self.open.append(issue)

    def focus(self, observer):
        """Prefer a measured frontier to an unrelated or already-recovered incident."""
        def rank(issue):
            chain = observer.chains.get(issue["query"])
            if chain and issue["stage"] == chain["current"] + 1:
                priority = 0
            elif issue.get("dependency"):
                priority = 1
            else:
                priority = 2
            return priority, issue["state"] == UNKNOWN, issue["event_index"]
        return min(self.open, key=rank, default=None)


def pending_measurement(task, process):
    """Name an unobserved stage without fabricating a camera, step, or physical cause."""
    frontier = process.get("first_unresolved_by_target", {})
    prefixes = process.get("prefix_by_target", {})
    for query in TARGETS[task]:
        stage = frontier.get(query, {})
        if stage.get("stage") in range(1, 6):
            return {"query": query, "stage": stage["stage"], "state": stage.get("state", UNKNOWN),
                    "kind": "missing_measurement", "step": None}
    if prefixes and all(prefixes.get(q) == 5 for q in TARGETS[task]):
        return None
    return {"kind": "missing_measurement", "state": UNKNOWN, "step": None}


def plain(value):
    if hasattr(value,"tolist"):return value.tolist()
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def failed_inspection(events, issue):
    """Select public captures from a still-unresolved package inspection, in event order."""
    if not issue or issue.get("stage") != 1 or issue.get("query") not in ("alphabet soup","tomato sauce"):
        return None
    target=issue["query"]
    receipts=[(i,e) for i,e in enumerate(events) if e.get("kind")=="skill_receipt"
              and e.get("operation")=="look_closer" and e.get("query")==target]
    if not receipts:
        return None
    index,receipt=receipts[-1]
    start,end=receipt.get("start_step"),receipt.get("end_step")
    def moved(event):
        return (not (type(event.get("macro_before")) is int and event.get("macro_before")==event.get("macro_after"))
                and type(event.get("start_step")) is int and type(event.get("end_step")) is int
                and event["start_step"]<event["end_step"]==event.get("step"))
    if (receipt.get("status") in (None,"ok") or receipt.get("result") or not moved(receipt) or type(start) is not int
            or type(end) is not int or start>=end or end!=receipt.get("step")
            or any(e.get("kind")=="identity" and e.get("query")==target for e in events[index+1:])):
        return None
    recovered=max((i for i,e in enumerate(events[:index]) if e.get("query")==target
                   and (e.get("kind")=="identity" or e.get("kind")=="skill_receipt"
                        and e.get("operation")=="look_closer" and e.get("status")=="ok")),default=-1)
    attempts=[{k:e[k] for k in ("start_step","end_step","status","macro_before","macro_after") if k in e}
              for i,e in receipts if i>recovered and e.get("status") not in (None,"ok") and not e.get("result")
              and moved(e)]
    start=attempts[0]["start_step"]

    def measured(event):
        evidence=event.get("evidence") or {}
        fixed,wrist=evidence.get("fixed_id"),evidence.get("wrist_id")
        reading=(evidence.get("readings") or {}).get(wrist,{})
        step=event.get("step")
        if (event.get("kind")!="inspection_reading" or not fixed or not wrist or event.get("track_id")!=fixed
                or type(step) is not int or reading.get("observed_step")!=step or reading.get("observed_view")!="wrist"):
            return None
        words=reading.get("visible_words")
        ocr=[{"text":line["text"],"score":line.get("score")} for line in reading.get("ocr",[])
             if isinstance(line,dict) and isinstance(line.get("text"),str)]
        return {"step":step,"track_id":fixed,"wrist_id":wrist,"reading_query":event.get("query"),
                "visible_words":words if isinstance(words,str) else "","ocr":ocr,
                "model_category":reading.get("model_category"),"confirmed_product":reading.get("product")}

    def word_support(reading):
        # Rank views for display only. Prefix/suffix matches do not establish product identity.
        tokens=re.findall(r"[a-z]+",reading["visible_words"].lower())
        def score(words):
            scores=[max((len(t) for t in words if len(t)>=2 and (w.startswith(t) or w.endswith(t))),default=0)
                    for w in target.split()]
            supported=sum(s>0 for s in scores)
            return (supported,sum(scores)) if supported>1 or max(scores)>=3 else (0,0)
        ocr=[t for x in reading["ocr"] if type(x["score"]) in (float,int) and x["score"]>=.75
             for t in re.findall(r"[a-z]+",x["text"].lower())]
        return max(score(tokens),score(ocr))

    all_reads=[r for e in events[:index+1] if (r:=measured(e))]
    def in_attempt(step):
        return any(a["start_step"]<step<=a["end_step"] for a in attempts)
    inside=[r for r in all_reads if r["reading_query"]==target and in_attempt(r["step"])]
    # A final motion may end in a rejected or occluded view with no package reading.
    views=[e for e in events[:index+1] if e.get("kind") in ("inspection_view","inspection_outcome","inspection_reading")
           and e.get("query")==target and type(e.get("step")) is int and in_attempt(e["step"])]
    if not views:
        return None
    track_ids={r["track_id"] for r in inside} | {e["track_id"] for e in views if e.get("track_id")}
    selected={}
    def add(step,role,reading=None):
        moment=selected.setdefault(step,{"step":step,"roles":[]})
        moment["roles"].append(role)
        if reading:moment.update(reading)
    add(start,"failed_call_start")
    add(end,"last_inspection_scene",next((r for r in reversed(inside) if r["step"]==end),None))
    if inside:
        best=max(inside,key=lambda r:(word_support(r),r["step"]))
        if word_support(best)[1]:
            add(best["step"],"strongest_partial_text",best)
        if inside[-1]["step"]<end:
            add(inside[-1]["step"],"last_matched_reading",inside[-1])
    hints={(e.get("track_id"),e.get("source_step")) for e in events[:index+1] if e.get("kind")=="inspection_pose_hint"
           and e.get("query")==target and e.get("track_id") in track_ids}
    clues=[r for r in all_reads if r["step"]<start and (r["track_id"],r["step"]) in hints and word_support(r)[1]]
    if clues and len(selected)<4:
        prior=max(clues,key=lambda r:(word_support(r),r["step"]))
        add(prior["step"],"prior_same_track_text_hint",prior)
    return {"target":target,"operation":"look_closer","status":receipt["status"],"start_step":start,"end_step":end,
            "candidate_tracks":sorted(track_ids),"attempts":attempts,"moments":[selected[k] for k in sorted(selected)]}


def moment_tag(moment):
    roles=moment["roles"]
    if "failed_call_start" in roles:return "before"
    if "last_inspection_scene" in roles:return "after"
    if "prior_same_track_text_hint" in roles:return "prior_clue"
    return "reading" if "strongest_partial_text" in roles else "last_reading"


def pose_summary(obs):
    value={out: plain(obs[key]) for key,out in (("step","step"),("eef_pos","eef_xyz"),
           ("eef_quat","eef_quat_xyzw")) if key in obs}
    joints=vector(plain(obs.get("gripper_qpos")),2)
    if joints:
        value["gripper_opening_m"]=abs(joints[0]-joints[1])
    return value


def snapshot(folder,obs):
    import numpy as np
    from PIL import Image
    folder.mkdir(parents=True,exist_ok=True)
    calibration={};geometry={};links={}
    for cam,aliases in (("agentview",("agentview",)),("wrist",("wrist","robot0_eye_in_hand"))):
        for key in ("images","depth","camera_intrinsics","camera_extrinsics"):
            data=obs.get(key,{})
            name=next((a for a in aliases if a in data),None)
            if name is None:continue
            if key=="images":
                a=np.asarray(data[name])
                if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3:continue
                file=folder/(cam+".png");Image.fromarray(a).save(file);links[cam]=str(file.name)
            else:
                arr=np.asarray(data[name])
                if arr.dtype.kind not in "fui":continue
                geometry[key+"_"+cam]=arr
                calibration[key+"_"+cam]=name
    if geometry:np.savez_compressed(folder/"geometry.npz",**geometry)
    data={k:plain(obs[k]) for k in ("step","instruction","eef_pos","eef_quat","gripper_qpos","gripper_opening") if k in obs}
    data.update(camera_source_keys=calibration,images=links,
                calibration_source="Public harness camera intrinsics and extrinsics as supplied. The reset calibration snapshot is not measured wrist pose at this step.",
                wrist_calibration_is_dynamic_ground_truth=False)
    hashes={file:sha256((folder/file).read_bytes()).hexdigest() for file in list(links.values())+(["geometry.npz"] if geometry else [])}
    data["artifact_sha256"]=hashes
    (folder/"public.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    return hashes


class Recorder:
    def __init__(self,folder=None):
        self.folder=Path(folder) if folder else None
        self.pair=[]
        self.last_public_step=None
        self.failure_saved=False
        self.waiting_for_after=False
        self.selection=None
        self.frames={}
        self.events=[]
        self.motions=[]
        self.lock=RLock()
        self.timeline=FailureTimeline()
        self.observer=None
        self.incident_pairs={}
        self.pose_samples={}
        self.motion_start=None
        self.first_public=None
        self.last_motion_pair=None
        self.latest_problem=None
        self.inspection_frames={}
        self.window={}

    def frame(self,obs):
        with self.lock:
            step=plain(obs.get("step"))
            if type(step) is int and step>=0:
                self.last_public_step=step if self.last_public_step is None else max(self.last_public_step,step)
            if self.folder is None:return
            if self.pair and self.pair[-1].get("step")==obs.get("step"):return
            self.pair=(self.pair+[deepcopy(obs)])[-2:]
            if self.first_public is None:
                self.first_public=self.pair[-1]
            if type(step) is int:
                self.pose_samples[step]=pose_summary(obs)
            if self.motion_start is not None and type(step) is int and step > self.motion_start["step"]:
                end=self.pair[-1]
                self.motions[-1].update(end_step=step,after=pose_summary(end))
                self.last_motion_pair=[self.motion_start,end]
                self.motion_start=None
            # An issue at reset has no preceding step. Save reset and the next distinct
            # observation. Pairs hold references to private copies owned by this recorder.
            for index, pair in self.incident_pairs.items():
                if len(pair) == 1:
                    self.incident_pairs[index] = [pair[0], self.pair[-1]]
            if self.waiting_for_after:self.save_pair()

    def record_motion(self,obs,action,cost):
        if (cost or {}).get("macro_turn_increment",0)<=0:
            return
        with self.lock:
            self.motions.append({"step":obs.get("step"),"command":plain(action),"eef":plain(obs.get("eef_pos")),
                                 "before":pose_summary(obs),"end_step":None})
            if self.folder and self.pair and self.pair[-1].get("step")==obs.get("step"):
                self.motion_start=self.pair[-1]
                self.inspection_frames[self.motion_start["step"]]=self.motion_start

    def event_pair(self, step, zero_motion=False):
        if self.last_motion_pair and self.last_motion_pair[-1]["step"]==step:
            return self.last_motion_pair
        if not self.pair or self.pair[-1]["step"]!=step:
            return []
        return self.pair[-1:] if zero_motion else list(self.pair)

    def save_event(self,event):
        # Publish only physical measurements and public image evidence for language feedback.
        with self.lock:
            clean=plain(event)
            if clean.get("kind")=="skill_receipt":
                for field,step_field in (("before","start_step"),("after","end_step")):
                    sample=self.pose_samples.get(clean.get(step_field))
                    if sample is not None:
                        clean[field]={**sample,**(clean.get(field) or {})}
            self.events.append(clean)
            if self.folder:
                kind,status=clean.get("kind"),clean.get("status")
                if (kind in ("inspection_view","inspection_reading","inspection_pose_hint","inspection_outcome","skill_receipt")
                        and clean.get("query") in ("alphabet soup","tomato sauce")
                        and self.pair and self.pair[-1].get("step")==clean.get("step")):
                    self.inspection_frames[clean["step"]]=self.pair[-1]
                failed=(kind=="skill_receipt" and status!="ok" and clean.get("operation") not in
                        ("holding","in_container","candidates","grasp_options") or
                        kind=="motion_check" and status in ("failed","rejected","blocked") or
                        kind=="grip_recovery" and clean.get("safe_to_open") is False)
                if failed:
                    zero=(kind=="skill_receipt" and type(clean.get("macro_before")) is int
                          and clean["macro_before"]==clean.get("macro_after"))
                    pair=self.event_pair(clean.get("step"),zero_motion=zero)
                    if pair:
                        self.latest_problem=(pair,clean,zero)
                elif kind=="skill_receipt" and status=="ok" and self.latest_problem:
                    prior=self.latest_problem[1]
                    start,end,step=clean.get("start_step"),clean.get("end_step"),prior.get("step")
                    if (clean.get("query")==prior.get("query") and (prior.get("operation")==clean.get("operation") or
                            (prior.get("kind") in ("motion_check","grip_recovery") and
                             all(type(v) is int for v in (start,end,step)) and start<=step<=end))):
                        self.latest_problem=None
                self.folder.mkdir(parents=True,exist_ok=True)
                with (self.folder/"measurements.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(clean,ensure_ascii=False,allow_nan=False)+"\n")

    def observe_process(self, observer):
        """Call immediately after the frozen ProcessObserver consumes its public event."""
        if not self.events:
            return
        with self.lock:
            self.observer = observer
            index = len(self.events) - 1
            self.timeline.update(observer, self.events[index], index)
            # Only the earliest open observation in each equivalent priority bucket can
            # become the selected frame. Bound memory by queries, stages and three states.
            needed = {}
            for issue in self.timeline.open:
                key = (issue["query"], issue["stage"], issue["state"])
                needed.setdefault(key, issue["event_index"])
            self.incident_pairs = {i: self.incident_pairs[i] for i in needed.values() if i in self.incident_pairs}
            if (self.folder and index in needed.values()
                    and any(frame.get("step") == self.events[index].get("step") for frame in self.pair)):
                self.incident_pairs[index] = self.event_pair(self.events[index].get("step"))

    def save_pair(self,terminal=False):
        with self.lock:self._save_pair(terminal)

    def _save_pair(self,terminal):
        if self.folder is None or self.failure_saved or not self.pair:return
        if len(self.pair)==1 and not terminal:
            self.waiting_for_after=True
            return
        if self.waiting_for_after or not terminal:
            self.selection="first_measured_failure" if len(self.pair)==2 else "first_failure_only_available_frame"
        else:
            self.selection="last_observed_pair" if len(self.pair)==2 else "only_available_frame"
        self._persist(self.pair)

    def _persist(self,pair,tags=("before","after")):
        for tag,obs in zip(tags,pair):
            dest=self.folder/tag
            hashes=snapshot(dest,obs)
            self.frames[tag]={"step":int(obs["step"]),"artifact_sha256":hashes,
                "views":{c:str((dest/(c+".png")).relative_to(self.folder.parent.parent)).replace("\\","/") for c in ("agentview","wrist") if (dest/(c+".png")).is_file()}}
        self.failure_saved=True

    def finish(self,official_success=None):
        with self.lock:
            if self.folder and self.pair and not self.failure_saved:
                issue = self.timeline.focus(self.observer) if official_success is not True and self.observer is not None else None
                inspection=failed_inspection(self.events,issue)
                pair = self.incident_pairs.get(issue["event_index"]) if issue else None
                problem=self.latest_problem if official_success is not True else None
                if problem and not pair and self.last_motion_pair and problem[1].get("step",-1)<self.last_motion_pair[-1]["step"]:
                    problem=None
                event=issue;zero=False
                if problem and (not pair or (problem[1].get("step")==issue.get("step") and
                                              problem[1].get("query")==issue.get("query"))):
                    pair,event,zero=problem
                    self.selection="rejected_without_motion" if zero else "measured_skill_problem"
                elif pair:
                    self.selection="unresolved_public_measurement"
                elif self.motion_start is not None:
                    pair=[self.motion_start];self.selection="macro_without_observed_end"
                elif self.last_motion_pair:
                    pair=self.last_motion_pair;self.selection="last_completed_macro"
                else:
                    pair=[self.first_public]
                    self.selection="no_observed_action_or_problem"
                event=event or {}
                recorded=next((i+1 for i,m in reversed(list(enumerate(self.motions))) if len(pair)==2 and
                               m["step"]==pair[0]["step"] and m.get("end_step")==pair[-1]["step"]),None)
                self.window={"selection":self.selection,"before_step":pair[0]["step"],"after_step":pair[-1]["step"] if len(pair)>1 else None,
                             "event_step":event.get("step"),"event_kind":event.get("kind"),"operation":event.get("operation"),
                             "status":event.get("status"),"macro_turn_in_picture":recorded,
                             "call_used_zero_macros":zero if event.get("kind")=="skill_receipt" else None,
                             "pictured_motion_preceded_rejection":bool(zero and recorded)}
                if inspection and all(m["step"] in self.inspection_frames for m in inspection["moments"]):
                    self.selection="failed_package_inspection"
                    self.window={"selection":self.selection,"before_step":inspection["start_step"],"after_step":inspection["end_step"],
                                 "event_kind":"skill_receipt","event_step":inspection["end_step"],"operation":"look_closer",
                                 "status":inspection["status"],"call_used_zero_macros":False,"inspection":inspection}
                    self._persist([self.inspection_frames[m["step"]] for m in inspection["moments"]],
                                  [moment_tag(m) for m in inspection["moments"]])
                else:
                    self._persist(pair or self.pair)
            else:
                self.save_pair(terminal=True)
        if self.folder:
            self.folder.mkdir(parents=True,exist_ok=True)
            (self.folder/"commands.json").write_text(json.dumps(self.motions,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            if self.window:
                (self.folder/"window.json").write_text(json.dumps(self.window,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        self.inspection_frames.clear()
        return self.frames


class PublicPolicy:
    family="agentic"
    control_mode="macro_target_eef"
    keys=("images","depth","camera_intrinsics","camera_extrinsics","instruction","step","remaining_steps",
          "eef_pos","eef_quat","gripper_opening","gripper_qpos","joint_pos","joint_vel")
    def __init__(self,policy,recorder):
        self.policy=policy
        self.recorder=recorder
    def reset(self,meta):
        self.policy.reset({k:meta[k] for k in ("instruction","standard_steps","extended_steps","max_macro_turns","control_mode")})
    def act(self,obs):
        public={k:obs[k] for k in self.keys if k in obs}
        self.recorder.frame(public)
        action,cost=self.policy.act(public)
        self.recorder.record_motion(public,action,cost)
        return action,cost
    def close(self):
        self.policy.close()


class EndObserver:
    """The final macro may terminate the task before another policy.act can observe it."""
    def __init__(self,env,recorder):
        self.env=env;self.recorder=recorder
    def __getattr__(self,k):
        return getattr(self.env,k)
    def step_macro(self,*args,**kwargs):
        result=self.env.step_macro(*args,**kwargs)
        self.recorder.frame({k:result[0][k] for k in PublicPolicy.keys if k in result[0]})
        return result

