"""V5 bowl public-only replay. The sensor mode revisits saved frames without starting LIBERO."""
import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path


def audit_replay(audit):
    """Check what the old evidence can establish, independent of new sensor inference."""
    report=json.loads(audit.read_text(encoding="utf-8"))
    rows=[]
    for pair in report["黑碗"]:
        before=pair["R6"]
        plates=sorted(before["plate_boxes"],key=lambda b:-b["score"])
        lift=before["short_lift"]
        rows.append(dict(start=pair["public_start"],trial=before["public_trial"],plate_candidates=len(plates),
                         first_minus_second=round(plates[0]["score"]-plates[1]["score"],3) if len(plates)>1 else None,
                         visual_audit_of_first="visible shallow plate" if pair["public_start"] in report["四张公开多盘首帧目视"] else None,
                         actual_old_macros=before["arm_macro_commands"],source=before["chosen_grasps"],
                         actual_old_lift=lift))
    return dict(evidence="V4 archived candidates and measured actions; joint V5 identity needs the pixel masks and depth",
                rows=rows)


def first_observation(folder):
    import numpy as np
    from PIL import Image

    record=json.loads((folder/"source.json").read_bytes())
    allowed={"dev_001":"1","dev_003":"3","dev_014":"12"}
    eid=folder.name
    if eid not in allowed or record["public_start"]!=eid or record["step"]!=0 or record["archive"]!="training-campaign-diagnosis.tar" or record["member_prefix"]!=f"runs/campaign/frames/diagnosis/{allowed[eid]}/decisions/s0000/":
        raise ValueError("Unexpected public first frame")
    for name in ("agentview.png","wrist.png","robot.json","geometry.npz"):
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=record["sha256"][name]:
            raise ValueError("Public first-frame checksum mismatch: "+name)
    obs=json.loads((folder/"robot.json").read_bytes())
    if obs["step"]!=0:
        raise ValueError("Source is not the pre-action observation")
    views=("agentview","wrist")
    obs["images"]={view:np.asarray(Image.open(folder/(view+".png")).convert("RGB")) for view in views}
    with np.load(folder/"geometry.npz",allow_pickle=False) as data:
        for key in ("depth","camera_intrinsics","camera_extrinsics"):
            obs[key]={view:data[key+"_"+view].copy() for view in views if key+"_"+view in data}
    return obs


def sensor_replay(root,release_tag,out,first_dir=None):
    prior=root/"agent-rsi-v3"
    release=prior/"releases"/release_tag
    code=release/"layout/tools/agent_rsi_v2"
    sys.path[:0]=[str(code),str(root/"agent-rsi/sources/libero-rsi-bench")]
    from public_replay_scene import rehydrate
    from bowl_v5 import base, between_report, rim_contacts
    from rsi_engine_v2 import live_stack

    if first_dir:
        rows=[(eid,None,first_observation(first_dir/eid)) for eid in ("dev_001","dev_003","dev_014")]
    else:
        study=prior/"v4/runs/formal-v3"
        with sqlite3.connect((study/"campaign.sqlite").as_uri()+"?mode=ro",uri=True) as db:
            state=json.loads(db.execute("select data from state where id=1").fetchone()[0])
            public=set(state["plan"]["probe"]["spatial"])
            recorded=db.execute("select eid,id from trials where phase='r06p' and status='scored' order by slot").fetchall()
        if len(recorded)!=8 or {r[0] for r in recorded}!=public:
            raise ValueError("R06 must contain exactly the registered eight public bowl starts")
        rows=[(eid,number,rehydrate(study/"trials"/str(number)/"before")) for eid,number in recorded]
    out.parent.mkdir(parents=True,exist_ok=True)
    vision,_=live_stack(json.loads((release/"runtime.json").read_bytes()),out.with_suffix(".provider.json"))
    results=[]
    for eid,number,obs in rows:
        vision.reset()
        scene=vision.analyze(obs,list(base.BASIC["spatial"]),view="agentview")
        report=between_report(scene,"black bowl","plate","ramekin")
        row=dict(public_start=eid,public_trial=number,step=int(obs["step"]),
                 initial_frame=int(obs["step"])==0,relation=report,
                 fixed_candidates=[{k:o.get(k) for k in ("id","label","categories","bbox","score")} for o in scene["instances"]])
        obj=next((o for o in scene["instances"] if o["id"]==report["target_id"]),None)
        if obj is not None:
            pts=base.points(obj)
            floor=base.table_height(base.rgbd_cloud(obs,[obj]),pts)
            contacts=rim_contacts(pts,obs["eef_pos"],floor)
            row["geometric_contacts_before_robot_and_scene_checks"]=[
                dict(xyz=p.tolist(),normal=n.tolist(),width_m=w) for p,n,w in contacts]
        results.append(row)
    phase="archived_public_initial" if first_dir else "r06p"
    out.write_text(json.dumps({"source_phase":phase,"simulator_resets":0,"rows":results},indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--public-audit",type=Path,help="Read the existing V4 public audit JSON without GPU")
    source.add_argument("--root",type=Path,help="AutoDL project root containing agent-rsi-v3; uses locked live sensor")
    parser.add_argument("--release",default="53b4238ce251")
    parser.add_argument("--first-dir",type=Path,help="Three checked pre-action frames from the earlier public archive")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.public_audit:
        print(json.dumps(audit_replay(args.public_audit),indent=2))
    elif args.out is None:
        parser.error("Sensor replay requires --out")
    else:
        sensor_replay(args.root.resolve(),args.release,args.out,args.first_dir)
