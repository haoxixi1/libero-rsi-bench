"""Align old and new measured paths for the two drawer starts, using public camera observations only."""
from math import dist
from run_v8 import ROOT,setup


def audit():
    setup()
    import numpy as np
    from scipy.spatial.transform import Rotation
    from audit_v7 import read_rows
    from basket_v5 import depth_grid
    from contracts import GripperCalibration
    from skills_v2 import hand_volume
    from model_v7 import write
    old=ROOT.parent/"agent-rsi-v8/runs/agent"
    output={}
    for eid,study in (("dev_058","drawer-check-a"),("dev_064","drawer-check-b")):
        folder,old_row,old_events=read_rows(old,[eid])[eid]
        _,row,events=read_rows(ROOT/"runs"/study,[eid])[eid]
        first=[v for v in old_events if v["kind"]=="motion_check" and v["phase"].startswith("drawer_contact")]
        motion=[v for v in events if v["kind"]=="motion_check" and v["phase"].startswith("drawer_contact")]
        initial=next(v for v in events if v["kind"]=="drawer_geometry_recovery")
        model=next(x for x in events if x["kind"]=="identity" and x.get("query")=="middle drawer handle")
        axis=np.asarray(model["evidence"]["outward_unit"])
        tangent=np.cross(axis,[0.,0.,1.])
        actual_delta=np.asarray(initial["alternative_contact"])-np.asarray(initial["original_contact"])
        checks=[]
        for event in motion:
            v=np.asarray(event["eef_xyz"])-np.asarray(event["goal_xyz"])
            checks.append({"step":event["step"],"phase":event["phase"],"dx_dy_dz_mm":(1000*v).tolist(),
                           "outward_mm":1000*float(v@axis),"bar_mm":1000*float(v@tangent),
                           "up_mm":1000*float(v[2]),"distance_mm":1000*event["residual_m"],"angle_rad":event["angle_rad"]})
        assert len(first)==2 and all(abs(a["residual_m"]-b["residual_m"])<.0001 for a,b in zip(first,motion))
        # Depth constraints here represent visible surfaces, not unobserved contacts inside the geometry.
        with np.load(folder/"before/geometry.npz") as image:
            grid=depth_grid(image["depth_agentview"],image["camera_intrinsics_agentview"],image["camera_extrinsics_agentview"])
        points=grid.reshape(-1,3);points=points[np.isfinite(points).all(axis=1)]
        hits=[]
        for command in [e for e in events if e["kind"]=="v8_command" and e["phase"]=="drawer_contact"]:
            pose=np.eye(4);pose[:3,3]=command["goal_xyz"];pose[:3,:3]=Rotation.from_rotvec(command["rot_aa"]).as_matrix()
            occupied=hand_volume(points,pose,GripperCalibration(),.080)
            hits.append({"command_step":command["step"],"fixed_depth_pixels_inside_open_hand_envelope":int(occupied.sum())})
        output[eid]={"original_official":old_row["official"],"recovery_official":row["official"],
                     "old_and_new_original_path_reproduced":True,"contact_attempts":checks,"original_camera_step":0,
                     "original_repeat_distance_mm":1000*dist(first[0]["eef_xyz"],first[1]["eef_xyz"]),
                     "delta_recovery_contact_world_mm":(1000*actual_delta).tolist(),"recovery_along_bar_mm":1000*float(actual_delta@tangent),
                     "recovery_outward_mm":1000*float(actual_delta@axis),"visible_hand_envelopes":hits,
                     "recovery_sweep_hits_excluding_target":initial["visible_sweep_hits"],
                     "old_photos":{k:f["step"] for k,f in old_row["frames"].items() if f},
                     "data_limit":"The cameras measure visible surfaces. Neither collision partners nor contact forces are supplied."}
    write(ROOT/"results/drawer-path-evidence.json",output)
    for e,r in output.items():print(e,r["visible_hand_envelopes"],r["original_repeat_distance_mm"],r["recovery_along_bar_mm"])


if __name__=="__main__":
    audit()
