"""Offline replay of the two public S2.4 long-horizon probes through the S2.5 cloud request builder."""
import argparse
import base64
from collections import defaultdict
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import deepseek_v2 as cloud
from evidence_v2 import Recorder, failed_inspection
from feedback_v2 import digest, export_feedback
from policy_review_v2 import canonical_source
from process_eval import ProcessObserver


ARCHIVED_PARENT = "936252dd05668777b99cb6180275992be65b01347ca69ee42ef8bf7af08f7009"
PUBLIC = {"7":("dev_076",[56,82,100,139]),"8":("dev_078",[81,114])}
CAMERAS = ("agentview","wrist")


def read_json(path):
    return json.loads(path.read_bytes())


def replay_trial(public,trial,study):
    case,expected=PUBLIC[trial]
    folder=public/"trials"/trial
    result=read_json(folder/"result.json")
    assert result["official"]["episode_id"]==case and result["official"]["split"]=="dev"
    original=[result["frames"][tag]["step"] for tag in ("before","after")]
    archive_events=(folder/"measurements.jsonl").read_bytes()
    grouped=defaultdict(list)
    for line in archive_events.splitlines():
        event=json.loads(line);grouped[event["step"]].append(event)
    commands=read_json(folder/"commands.json")
    by_step={c["step"]:c for c in commands}
    assert len(commands)==len(by_step)
    rec=Recorder(study/"trials"/trial)
    proc=ProcessObserver("long",rec.save_event)
    for cap in sorted((folder/"public").glob("s[0-9][0-9][0-9][0-9]")):
        obs=read_json(cap/"robot.json");step=obs["step"]
        assert cap.name==f"s{step:04d}"
        obs["images"]={}
        for cam in CAMERAS:
            with Image.open(cap/(cam+".png")) as img:
                assert img.mode=="RGB"
                obs["images"][cam]=np.array(img)
        rec.frame(obs)
        for event in grouped.pop(step,[]):
            proc(event);rec.observe_process(proc)
        if step in by_step:rec.record_motion(obs,by_step[step]["command"],{"macro_turn_increment":1})
    assert not grouped
    assert proc.result(end_step=rec.last_public_step)["prefix_by_target"]==result["process"]["prefix_by_target"]
    frames=rec.finish(official_success=result["official"]["success_1_0x"])
    assert rec.selection=="failed_package_inspection" and sorted(v["step"] for v in frames.values())==expected
    for frame in frames.values():
        for cam,name in frame["views"].items():
            actual=(folder/"public"/f"s{frame['step']:04d}"/(cam+".png")).read_bytes()
            copy=study/name
            with Image.open(copy) as saved,Image.open(BytesIO(actual)) as archived:
                assert saved.size==archived.size and saved.tobytes()==archived.tobytes()
            # Pillow encodings may differ across versions. Restore the exact original
            # lossless source after checking the saved pixels correspond to this step.
            copy.write_bytes(actual)
            frame["artifact_sha256"][cam+".png"]=digest(actual)
    source={"archive_case":case,"old_pictured_steps":original,"selected_steps":expected,
            "events_sha256":digest(archive_events),"commands_sha256":digest((folder/"commands.json").read_bytes()),
            "scored_process_reproduced":True,"last_archived_public_step":rec.last_public_step}
    return {"id":trial,"task":"long","status":"scored","phase":"r01p","source_role":"development_probe",
            "result":dict(result,frames=frames,frame_selection=rec.selection)},source


def inspect_pixels(archive_folder,packet_folder,case,expected):
    measurements=case["nearby_public_measurements"]
    photos=[];files=[];boxes=[]
    for asset in case["images"]:
        raw=(packet_folder/asset["file"]).read_bytes()
        assert len(raw)<=1200000 and digest(raw)==asset["sha256"]
        files.append({"file":asset["file"],"layout":asset["layout"],"bytes":len(raw),"sha256":digest(raw)})
        with Image.open(BytesIO(raw)) as picture:
            for p in cloud.capture_panels(asset):
                step,cam=p["step"],p["camera"];y=p.get("y_offset",0)
                source=archive_folder/"public"/f"s{step:04d}"/(cam+".png")
                assert p["source_sha256"]==digest(source.read_bytes())
                with Image.open(source) as actual:
                    w,h=actual.size
                    assert p["sensor_width"]==w and p["height"]==h
                    clean=picture.crop((0,y,w,y+h))
                    assert clean.tobytes()==actual.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
                    assert digest(actual.tobytes())==p["source_rgb_sha256"] and digest(clean.tobytes())==p["clean_rgb_sha256"]
                attached=[b for m in measurements for b in m.get("image_boxes",[]) if b.get("file")==asset["file"]
                          and b.get("panel_id")==p.get("panel_id")]
                for b in attached:
                    x0,y0,x1,y1=b["source_bbox_xyxy"]
                    assert (b["step"],b["camera"],b["bbox_xyxy"])==(step,cam,[w-x1,y+y0,w-x0,y+y1])
                    assert b["annotated_bbox_xyxy"]==[2*w-x1,y+y0,2*w-x0,y+y1]
                    if "panel_id" in p:assert b["box_label"]==p["panel_id"]+str(b["box_number"])
                    boxes.append((asset["file"],p.get("panel_id"),b["box_number"]))
                photos.append({"file":asset["file"],"step":step,"camera":cam,"panel":p.get("panel_id"),
                              "roles":p["roles"],"source_sha256":p["source_sha256"],"clean_rgb_sha256":p["clean_rgb_sha256"],
                              "y_offset":y,"numbered_objects":p.get("boxed_objects",0),"sensor_size":[w,h]})
    assert sorted((a["step"],a["camera"]) for a in photos)==sorted((s,c) for s in expected for c in CAMERAS)
    return photos,files,len(set(boxes))


def assert_rejected(packet,mutation):
    bad=deepcopy(packet)
    mutation(bad)
    try:cloud.verify_image_boxes(bad["examples"],{a["file"]:a for a in bad["attachments"]})
    except ValueError:return
    raise AssertionError("Mismatched camera text, row, or box label was accepted")


def replay(archive,out):
    if out.exists():raise FileExistsError("Choose a fresh evidence output")
    out.parent.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve()
    src=here.parents[2]/"s24"/"stage"/"task_long.py"
    assert digest(src.read_bytes())==ARCHIVED_PARENT
    source=canonical_source(src.read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=out.parent,prefix=".archive-inspect-") as temp:
        work=Path(temp);study=work/"study";deliver=work/"delivery";deliver.mkdir()
        rows=[];audit={}
        for trial in PUBLIC:
            row,record=replay_trial(archive,trial,study)
            rows.append(row);audit[trial]=record
        dst=deliver/"packet"
        packet=export_feedback(study,dst,task="long",parent="public-engineering-replay",
                               parent_sha=digest(source.encode()),source=source,rows=rows)
        body,images,parent=cloud.patch_input(dst/"feedback.json")
        assert parent==source and cloud.encode(packet)==cloud.encode(body["feedback"]) and len(images)==8
        prepared=cloud.run(cloud.parser().parse_args(["--out",str(deliver/"prepared"),"patch","--feedback",str(dst/"feedback.json")]))
        assert prepared["mode"]=="prepared_only" and not (deliver/"prepared"/"dispatch.json").exists()
        _,wire=cloud.wire_payload(body,images,32768)
        wire_raw=cloud.encode(wire).encode()
        assert digest(wire_raw)==prepared["request_sha256"]
        parts=wire["messages"][1]["content"]
        assert len(parts)==17 and all(public_id not in parts[0]["text"] for public_id,_ in PUBLIC.values())
        for (_,img),part in zip(images,parts[2::2]):
            assert part["type"]=="image_url" and part["image_url"]["detail"]=="original"
            assert base64.b64decode(part["image_url"]["url"].split(",",1)[1],validate=True)==img
        for case in packet["examples"]:
            trial={"P01":"7","P02":"8"}[case["slot"]]
            expected=PUBLIC[trial][1]
            moments=case["inspection_sequence"]["moments"]
            assert [m["step"] for m in moments]==expected
            if trial=="7":
                assert [(m["step"],m.get("visible_words")) for m in moments]==[(56,"TOM SA"),(82,None),(100,"TOM SAU"),(139,"")]
                assert moments[0]["track_id"]==moments[2]["track_id"] and moments[0]["reading_query"]=="alphabet soup"
            else:
                assert moments[-1]["visible_words"]=="Nutrition Facts"
            photos,files,n=inspect_pixels(archive/"trials"/trial,dst,case,expected)
            assert n>0 and len(files)==4
            audit[trial].update(inspection_sequence=case["inspection_sequence"],pictured_frames=photos,
                                attachment_files=files,unique_numbered_boxes=n,
                                blind_validation_disclosed=False)
        selected=next(i for i,c in enumerate(packet["examples"]) if c["slot"]=="P01")
        def swap_word(p):
            p["examples"][selected]["inspection_sequence"]["moments"][2]["visible_words"]="invented"
        def wrong_camera(p):
            p["examples"][selected]["inspection_sequence"]["moments"][0]["pictured_cameras"]=["wrist"]
        def wrong_box(p):
            box=next(b for m in p["examples"][selected]["nearby_public_measurements"] for b in m.get("image_boxes",[]) if b.get("panel_id"))
            box["box_label"]="X99"
        for change in (swap_word,wrong_camera,wrong_box):assert_rejected(packet,change)
        (deliver/"receipt.json").write_text(json.dumps({
            "schema":"air5023-s25-real-inspection-feedback-replay-v1",
            "scope":"Two named public S2.4 infrastructure probes; the reference parent is used only to exercise the request format.",
            "simulation_resets":0,"cloud_requests":0,"validation_or_test_cases_read":0,"formal_campaign_episode_delta":0,
            "operations":["Recorder.frame","Recorder.record_motion","ProcessObserver","Recorder.finish","export_feedback",
                          "deepseek_v2.patch_input","wire_payload","deepseek_v2.run prepared_only"],
            "wire_request_sha256":digest(wire_raw),"wire_encoded_bytes":len(wire_raw),
            "source_parent_sha256":ARCHIVED_PARENT,"packet_sha256":digest((dst/"feedback.json").read_bytes()),
            "implementation_sha256":{name:digest((here.parent/name).read_bytes()) for name in
                                    ("evidence_v2.py","feedback_v2.py","deepseek_v2.py","policy_review_v2.py","test_inspection_feedback_s25.py")},
            "actual_attachments":len(images),"unique_original_captures":sum(len(a["pictured_frames"]) for a in audit.values()),
            "total_attached_png_bytes":sum(len(bits) for _,bits in images),
            "tamper_checks":["text at step 100","missing claimed camera","misnumbered temporal box"],"cases":list(audit.values())
        },indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        deliver.rename(out)
    return read_json(out/"receipt.json")["wire_request_sha256"]


class FailedInspectionChecks(unittest.TestCase):
    def test_best_and_last_reading_survive_a_final_obstructed_view(self):
        target="tomato sauce"
        def reading(step,words,tid="a1"):
            return dict(kind="inspection_reading",query=target,step=step,track_id=tid,evidence={
                "fixed_id":tid,"wrist_id":"w2","readings":{"w2":{"visible_words":words,
                "observed_step":step,"observed_view":"wrist"}}})
        events=[reading(0,"TOM"),dict(kind="inspection_pose_hint",step=1,source_step=0,query=target,track_id="a1"),
                reading(4,"TOM SAU"),reading(6,"Nutrition Facts"),
                dict(kind="inspection_outcome",query=target,step=8,track_id="a1",status="unreadable_product"),
                dict(kind="skill_receipt",query=target,step=8,operation="look_closer",status="unreadable_product",
                     start_step=2,end_step=8,macro_before=1,macro_after=4,result=None)]
        seq=failed_inspection(events,{"stage":1,"query":target})
        self.assertEqual([(m["step"],m["roles"]) for m in seq["moments"]],[(2,["failed_call_start"]),
                         (4,["strongest_partial_text"]),(6,["last_matched_reading"]),(8,["last_inspection_scene"])])
        events[-1]["macro_after"]=1
        self.assertIsNone(failed_inspection(events,{"stage":1,"query":target}))

    def test_no_movement_recovery_and_target(self):
        gap={"stage":1,"query":"tomato sauce"}
        refusal=dict(kind="skill_receipt",operation="look_closer",query="tomato sauce",status="rejected",
                     start_step=0,end_step=0,step=0,result=None)
        self.assertIsNone(failed_inspection([refusal],gap))
        failure=dict(refusal,step=4,end_step=4)
        view={"kind":"inspection_outcome","query":"tomato sauce","step":4,"track_id":"a1"}
        self.assertEqual([m["step"] for m in failed_inspection([view,failure],gap)["moments"]],[0,4])
        for issue in (dict(gap,stage=2),dict(gap,query="middle drawer handle")):
            self.assertIsNone(failed_inspection([view,failure],issue))
        self.assertIsNone(failed_inspection([view,failure,dict(failure,status="ok",result="a1")],gap))
        self.assertIsNone(failed_inspection([view,failure,dict(view,kind="identity")],gap))
        retry=dict(failure,start_step=4,end_step=7,step=7)
        seq=failed_inspection([view,failure,dict(view,step=7),retry],gap)
        self.assertEqual([m["step"] for m in seq["moments"]],[0,7])
        self.assertEqual(len(seq["attempts"]),2)


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--archive",required=True,type=Path);cmd.add_argument("--out",required=True,type=Path)
    args=cmd.parse_args();print(replay(args.archive,args.out))

