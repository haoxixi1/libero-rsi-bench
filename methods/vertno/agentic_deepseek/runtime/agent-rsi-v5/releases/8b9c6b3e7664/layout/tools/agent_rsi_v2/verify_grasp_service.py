"""Run the two archived public point clouds through a dedicated seeded GraspGen process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from providers.grasp import GraspClient
from providers.grasp_seed import grasp_seed


def start(root, workspace, port, client, cache=None):
    upstream = root / "sources/GraspGen-2dd8852e"
    env = dict(os.environ)
    env.update(PYTHONPATH=str(upstream), CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2")
    # The custom Python 3.10 and Torch wheels use the same native library paths as V2.
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            parts = entry.read_bytes().split(b"\0")
            if b"client-server/graspgen_server.py" not in parts or b"5557" not in parts:
                continue
            for item in entry.with_name("environ").read_bytes().split(b"\0"):
                key, _, value = item.partition(b"=")
                if key in (b"LD_LIBRARY_PATH", b"PATH", b"CUDA_HOME", b"CONDA_PREFIX"):
                    env[key.decode()] = os.fsdecode(value)
            break
        except OSError:
            continue
    config = root / "models/adithyamurali/GraspGenModels/checkpoints/graspgen_franka_panda.yml"
    with (workspace/"logs/seeded-grasp.log").open("ab") as log:
        service = subprocess.Popen([str(root/"runtime/grasp/bin/python"), "-B", "-u",
                                    str(workspace/"providers/seeded_grasp_server.py"), "--config",
                                    str(config),"--port",str(port),*(["--cache",str(cache)] if cache else [])], cwd=upstream, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log,stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(90):
        if service.poll() is not None:
            raise RuntimeError("Dedicated grasp service exited; see seeded-grasp.log")
        try:
            meta = client._request({"action":"metadata"})
            if meta.get("seed_protocol") == "v3-sha256-request-v1":
                return service
        except TimeoutError:
            pass
        time.sleep(1)
    service.terminate()
    service.wait(timeout=20)
    raise TimeoutError("Seeded GraspGen did not become ready")


def simulate_request(client, cloud, seed):
    xyz = np.asarray(cloud, np.float32)
    xyz = np.ascontiguousarray(xyz - xyz.mean(axis=0,dtype=np.float64),dtype=np.float32)
    answer = client._request({"action":"infer","seed":seed,"point_cloud":xyz,"num_grasps":128,
                              "topk_num_grasps":32,"min_grasps":24,"max_tries":3})
    assert answer.get("seed")==seed and len(answer["confidences"])>0
    order = np.argsort(-answer["confidences"])
    poses, scores = answer["grasps"][order], answer["confidences"][order]
    digest = hashlib.sha256(poses.tobytes()+scores.tobytes()).hexdigest()
    return {"sha256":digest,"count":len(scores),"input_sha256":hashlib.sha256(xyz.tobytes()).hexdigest(),
            "seed":seed,"content_cache_hit":answer.get("cache_hit"),"cache_key":answer.get("cache_key")},poses,scores


def main(root, workspace, port, cache=None):
    config = root / "runs/infrastructure/s26-agent-eight/trials"
    data = []
    for trial,category in (("2","bowl"),("5","can")):
        scene = json.loads((config/trial/"visual-001.json").read_text())["result"]
        data.append(next(obj["points"] for obj in scene["instances"] if obj["label"]==category))
    health = GraspClient(port,timeout_ms=500)
    client = GraspClient(port,timeout_ms=90000)
    seeds = [grasp_seed("engineering-repro", "black bowl", 0),grasp_seed("engineering-repro","alphabet soup",0)]
    proc = start(root,workspace,port,health,cache)
    calls = []
    try:
        for idx in (0,0,1,0):
            calls.append(simulate_request(client,data[idx],seeds[idx]))
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    proc = start(root,workspace,port,health,cache)
    for idx in (1,0):
        calls.append(simulate_request(client,data[idx],seeds[idx]))
    report={"port":port,"pid":proc.pid,"service_restart":True,"calls":[v[0] for v in calls],"pairs":[]}
    for i,j in ((0,1),(0,3),(0,5),(2,4)):
        _,pa,sa=calls[i];_,pb,sb=calls[j]
        same=pa.shape==pb.shape and sa.shape==sb.shape
        report["pairs"].append({"calls":[i+1,j+1],"same_count":same,
             "max_pose_component_diff":float(np.max(np.abs(pa-pb))) if same else None,
             "max_score_diff":float(np.max(np.abs(sa-sb))) if same else None,
             "bitwise":calls[i][0]["sha256"]==calls[j][0]["sha256"]})
    report["passed"]=all(v["bitwise"] for v in report["pairs"])
    if cache:
        extra=simulate_request(client,data[0],seeds[0]+1)[0]
        report["different_seed"]=extra
        report["cold_pair_check"]=[v[0]["content_cache_hit"] for v in calls]
        report["passed"] = report["passed"] and report["cold_pair_check"]==[False,True,False,True,True,True] and extra["content_cache_hit"] is False
    name="grasp-paired-repeatability.json" if cache else "grasp-repeatability.json"
    (workspace/"evidence"/name).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path);cli.add_argument("workspace",type=Path)
    cli.add_argument("--port",type=int,default=5558)
    cli.add_argument("--cache",type=Path)
    args=cli.parse_args();main(args.root,args.workspace,args.port,args.cache)
