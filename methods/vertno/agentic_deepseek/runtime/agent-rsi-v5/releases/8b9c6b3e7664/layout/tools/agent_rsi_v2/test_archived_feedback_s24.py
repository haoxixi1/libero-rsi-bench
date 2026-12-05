"""Replay the archived S2.3 engineering public-camera stream through the production feedback reader."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
from deepseek_v2 import patch_input
from evidence_v2 import Recorder
from feedback_v2 import digest, export_feedback
from process_eval import ProcessObserver
from policy_review_v2 import canonical_source

ARCHIVE_SHA = "681d5fa07ef4c1e7e6fad83f956bfd773882819d43fc8f7b04aaf9df8794abb9"
CASES = {"1":("dev_051","goal",(85,94)), "2":("dev_026","object",(0,25))}


class Replay:
    def __init__(self, study, ident):
        self.eid,self.task,self.expected=CASES[ident]
        self.ident=ident
        self.rec=Recorder(study/"trials"/ident)
        self.scorer=ProcessObserver(self.task,self.rec.save_event)
        self.commands={}
        self.events={}
        self.result=None
        self.original={}
        self.latest=-1
        self.capture={}
        self.detector_views=[]
        self.detector_files=[]

    def flush(self):
        if not self.capture:
            return
        obs=json.loads(self.capture["robot.json"])
        step=obs["step"]
        assert step==self.latest
        obs["images"]={}
        for cam in ("agentview","wrist"):
            raw=self.capture[cam+".png"]
            with Image.open(BytesIO(raw)) as file:
                assert file.mode=="RGB"
                obs["images"][cam]=np.asarray(file).copy()
            if step in self.expected:
                self.original[step,cam]=raw
        self.rec.frame(obs)
        for event in self.events.pop(step,[]):
            self.scorer(event)
            self.rec.observe_process(self.scorer)
        if step in self.commands:
            self.rec.record_motion(obs,self.commands[step]["command"],{"macro_turn_increment":1})
        self.capture={}

    def take(self, name, data):
        if name=="commands.json":
            rows=json.loads(data)
            self.commands={row["step"]:row for row in rows}
            assert len(rows)==len(self.commands)
        elif name=="measurements.jsonl":
            for line in data.splitlines():
                event=json.loads(line)
                self.events.setdefault(event["step"],[]).append(event)
        elif name=="result.json":
            self.result=json.loads(data)
        elif name.startswith("visual-"):
            rec=json.loads(data);cam,step=rec["view"],rec["step"]
            if cam not in ("agentview","wrist"):return
            boxes=[dict(id=item["id"],label=item["label"],score=item.get("score"),bbox=item["bbox"],
                        source_camera=cam,source_step=step) for item in rec["result"].get("instances",[])
                   if isinstance(item,dict) and all(k in item for k in ("id","label","bbox"))]
            self.detector_views.append(dict(kind="camera_candidates",step=step,source_camera=cam,source_step=step,
                origin="archived_public_vision",source_record_sha256=digest(data),boxes=boxes))
            self.detector_files.append({"member":name,"camera":cam,"step":step,"sha256":digest(data)})
        else:
            step,name=name.split("/")[-2:]
            step=int(step[1:])
            if step!=self.latest:
                assert step>self.latest
                self.flush();self.latest=step
            self.capture[name]=data

    def export(self,study,out,source):
        archived_source_sha=digest(source.encode())
        source=canonical_source(source)
        self.flush()
        assert self.result["official"]["episode_id"]==self.eid and not self.events
        original=self.result
        archived_pair=[original["frames"][tag]["step"] for tag in ("before","after")]
        assert archived_pair==[449,450]
        frames=self.rec.finish(official_success=original["official"]["success_1_0x"])
        assert [frames[tag]["step"] for tag in ("before","after")]==list(self.expected)
        assert (self.scorer.result(end_step=self.rec.last_public_step)["prefix_by_target"]
                ==original["process"]["prefix_by_target"])
        # The recorder encodes RGB from memory. Preserve exact archived PNG bytes after checking
        # their pixel identity, so the exported source digest is also verifiable in the tarball.
        for tag in ("before","after"):
            step=frames[tag]["step"]
            for camera,rel in frames[tag]["views"].items():
                path=study/rel
                raw=self.original[step,camera]
                with Image.open(path) as saved, Image.open(BytesIO(raw)) as actual:
                    assert saved.size==actual.size and saved.tobytes()==actual.tobytes()
                path.write_bytes(raw)
                frames[tag]["artifact_sha256"][camera+".png"]=digest(raw)
        row={"id":self.ident,"task":self.task,"status":"scored",
             "result":dict(original,frames=frames,frame_selection=self.rec.selection)}
        (self.rec.folder/"camera-candidates.jsonl").write_text(
            "".join(json.dumps(e)+"\n" for e in self.detector_views),encoding="utf-8")
        # These inputs are the archived infrastructure study, never admitted to a real campaign.
        packet=export_feedback(study,out,task=self.task,parent="archived-s23-engineering-replay",
                               parent_sha=digest(source.encode()),source=source,rows=[row])
        body,images,parent=patch_input(out/"feedback.json")
        assert parent==source and len(images)==4 and len(packet["per_probe"])==1
        case=body["feedback"]["examples"][0]
        assert case["operation_trace"]=={"status":"not_recorded","calls":[]}
        assert [(a["camera"],a["step"]) for a in case["images"]]==[
            (camera,step) for step in self.expected for camera in ("agentview","wrist")]
        raw_images=dict(images)
        photos=[]
        for a in case["images"]:
            raw=self.original[a["step"],a["camera"]]
            assert a["source_sha256"]==digest(raw)
            assert a["sha256"]==digest(raw_images[a["file"]])
            with Image.open(BytesIO(raw)) as src,Image.open(BytesIO(raw_images[a["file"]])) as sent:
                assert sent.crop((0,0,src.width,src.height)).tobytes()==src.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
            photos.append({k:a[k] for k in ("file","camera","step","sensor_width","width","height","layout",
                          "source_sha256","source_rgb_sha256","clean_rgb_sha256","sha256")})
            if "annotated_rgb_sha256" in a:
                photos[-1]["annotated_rgb_sha256"]=a["annotated_rgb_sha256"]
        endrows=case["macro_commands"]["commands"]
        assert (endrows[-1]["step"],endrows[-1]["end_step"])==self.expected
        boxes=[b for event in case["nearby_public_measurements"] for b in event.get("image_boxes",[]) if b["status"]=="attached"]
        return {"archived_case":self.eid,"task":self.task,"original_idle_pair":archived_pair,
                "archived_source_sha256":archived_source_sha,"canonical_source_sha256":digest(source.encode()),
                "selected_steps":list(self.expected),"capture_basis":case["evidence_window"],"same_prefix":True,
                "original_command_count":len(self.commands),"original_paid_generations":0,
                "skill_receipts_available_in_original":False,
                "pictured_detector_sources":[v for v in self.detector_files if v["step"] in self.expected],
                "last_observed_motion":endrows[-1],"matched_box_observations":len(boxes),
                "unique_numbered_boxes":len({(b["file"],b["box_number"]) for b in boxes}),
                "photos":photos,"packet_sha256":digest((out/"feedback.json").read_bytes())}


def run(archive,out):
    if out.exists():raise FileExistsError("A fresh replay output directory is required")
    with archive.open("rb") as stream:
        hasher=sha256()
        for block in iter(lambda:stream.read(8*1024*1024),b""):hasher.update(block)
    assert hasher.hexdigest()==ARCHIVE_SHA
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=".public-replay-") as scratch:
        study=Path(scratch)/"study"
        packets=Path(scratch)/"packets";packets.mkdir()
        cases={ident:Replay(study,ident) for ident in CASES}
        sources={}
        with tarfile.open(archive,"r|gz") as tf:
            for member in tf:
                matched=re.fullmatch(r"remaining-two/trials/([12])/(commands\.json|measurements\.jsonl|result\.json|visual-\d+\.json|public/s\d+/(?:robot\.json|agentview\.png|wrist\.png))",member.name)
                if matched:
                    cases[matched[1]].take(matched[2],tf.extractfile(member).read())
                elif member.name in ("candidate/task_object.py","candidate/task_goal.py"):
                    sources[Path(member.name).stem[5:]]=tf.extractfile(member).read().decode("utf-8")
        results=[case.export(study,packets/case.eid,sources[case.task]) for case in cases.values()]
        receipt={"protocol":"S2.4 public evidence replay","source_archive":archive.name,"archive_sha256":ARCHIVE_SHA,
                 "source_scope":"Historical engineering observations, not campaign probe scores.",
                 "operations":["Recorder.frame","Recorder.record_motion","ProcessObserver","Recorder.finish",
                               "export_feedback","deepseek_v2.patch_input"],
                 "simulation_resets":0,"cloud_requests":0,"validation_cases_read":0,"cases":results}
        (packets/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        packets.rename(out)
        return [(i["archived_case"],i["selected_steps"],i["unique_numbered_boxes"]) for i in results]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.archive,args.out)))
