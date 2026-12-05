"""Re-evaluate the locked sensor on an archived, named public development image pair."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from PIL import Image


def rehydrate(folder):
    meta = json.loads((folder / "public.json").read_bytes())
    for name, digest in meta["artifact_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Public frame checksum mismatch")
    obs = {k: meta[k] for k in ("step", "instruction", "eef_pos", "eef_quat", "gripper_qpos") if k in meta}
    obs["images"] = {view: np.array(Image.open(folder / name)) for view, name in meta["images"].items()}
    with np.load(folder / "geometry.npz", allow_pickle=False) as geom:
        for key in ("depth", "camera_intrinsics", "camera_extrinsics"):
            obs[key] = {view: geom[key + "_" + view].copy() for view in obs["images"] if key + "_" + view in geom}
    return obs


def main(root, out):
    prior = root / "agent-rsi-v3"
    release = prior / "releases/53b4238ce251"
    code = release / "layout/tools/agent_rsi_v2"
    sys.path[:0] = list(map(str, (code, root / "agent-rsi/sources/libero-rsi-bench")))
    from rsi_engine_v2 import live_stack
    from providers.grasp_geometry import points
    from providers.vision_geometry import decode_mask
    study = prior / "v4/runs/formal-v3"
    out.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect((study / "campaign.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        state = json.loads(db.execute("select data from state where id=1").fetchone()[0])
        if "dev_089" not in state["plan"]["probe"]["long"]:
            raise ValueError("Only public probes are eligible")
        row = db.execute("select id from trials where phase='r08p' and eid='dev_089' and status='scored'").fetchone()
    pair = study / "trials" / str(row[0])
    folder = next(d for d in (pair / "before", pair / "after") if json.loads((d / "public.json").read_bytes())["step"] == 22)
    obs = rehydrate(folder)
    runtime = json.loads((release / "runtime.json").read_bytes())
    vision, _ = live_stack(runtime, out / "provider.json")
    vision.reset()
    arrays = {}
    manifest = {"source": str(folder), "step": obs["step"], "events": {}, "kind": "public replay; no simulator reset",
                "source_hashes": json.loads((folder / "public.json").read_bytes())["artifact_sha256"]}
    for view in ("agentview", "wrist"):
        res = vision.analyze(obs, ["basket"], view=view)
        manifest["events"][view] = []
        for i, obj in enumerate(res["instances"]):
            key = f"{view}_{i}"
            item = {k: obj.get(k) for k in ("id", "label", "labels", "score", "bbox", "source_camera", "source_step")}
            item["key"] = key
            material = obj.get("mask")
            if material is not None:
                arrays[key + "_mask"] = decode_mask(material) if isinstance(material, dict) else np.asarray(material)
            arrays[key + "_points"] = points(obj)
            manifest["events"][view].append(item)
    np.savez_compressed(out / "segmentation.npz", **arrays)
    for q in ("agentview", "wrist"):
        Image.fromarray(obs["images"][q]).save(out / (q + ".png"))
    for name in ("geometry.npz", "public.json"):
        (out / name).write_bytes((folder / name).read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False))
    print(json.dumps(manifest["events"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), args.out.resolve())
