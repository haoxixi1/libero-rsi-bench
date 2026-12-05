"""Run both cameras on eight archived development starts, without labels or simulator resets."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from gate_a_frames import TASKS, canonical as frame_json, digest, load_index, observation, read, save, source
from preflight_lock import BACKEND, GRASP_FILES, INDEX_SHA, SCHEMA, STARTS, VIEWS, canonical, passed_checks
from providers import grasp_geometry as geometry
from providers.grasp import GraspClient
from providers.identity import PRODUCTS
from providers.vision import VisionClient
from providers.vision_geometry import decode_mask, frame_arrays, pixel_box, upright_box
from rsi_engine_v2 import GpuSampler, PinnedVision
from skills_v2 import BASIC


def runtime_snapshot(project, inherited, vision, fingerprint, port, grasp):
    old = read(inherited)
    config = project / "models/adithyamurali/GraspGenModels/checkpoints/graspgen_franka_panda.yml"
    driver = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv,noheader"], text=True, timeout=10).strip()
    packages = {n: metadata.version(n) for n in ("mujoco", "robosuite", "numpy", "scipy", "Pillow", "pyzmq",
                                                  "msgpack-numpy", "torch")}
    return {"schema": "air5023-sam31-runtime-v1", "simulator": old["simulator"], "assets": old["assets"],
            "vision": vision, "provider_fingerprint": fingerprint, "vision_port": port,
            "grasp": grasp.verify_stack(config, GRASP_FILES),
            "dependencies": {"sim_client": packages, "sim_python": platform.python_version(), "gpu": driver,
                             "vision": vision["settings"]["runtime"], "v1_lock_sha256": digest(inherited.read_bytes())},
            "determinism": {"sim": old["determinism"]["sim"], "bitwise_repeatability_tested": False}}


def drawer_result(items, target):
    handles = [i for i in items if geometry.matches(i, "drawer handle")]
    fits = [g for cabinet in items if geometry.matches(cabinet, "cabinet")
            if (g := geometry.drawer_geometry(handles, cabinet)) is not None]
    result = {"handle_ids": [h["id"] for h in handles], "fit_valid": False}
    if len(fits) == 1 and fits[0].handle["id"] == target:
        fit = fits[0]
        result.update(fit_valid=True, middle_id=target, outward_unit=fit.outward.tolist(),
                      handle_world=geometry.center(fit.handle).tolist(), front_world=fit.front_point.tolist())
    return result


def overlay(obs, scene, drawer, path):
    view = scene["view"]
    rgb, _, intrinsics, transform, _ = frame_arrays(obs, view)
    # Reflect RGB, masks and coordinates together so label text stays legible.
    pixels = rgb[:, ::-1].copy()
    colors = [(255, 204, 64), (75, 230, 214), (248, 132, 174), (127, 181, 255)]
    boxes, legend = [], []
    for n, item in enumerate(scene["instances"]):
        color = colors[n % len(colors)]
        mask = decode_mask(item["mask"])[:, ::-1]
        pixels[mask] = pixels[mask] * .62 + np.asarray(color) * .38
        x0, y0, x1, y1 = upright_box(item["bbox"], rgb.shape[1])
        boxes.append((item["id"], (x0, y0, x1 - 1, y1 - 1), color))
        line = item["id"] + " " + item["label"]
        if item.get("identity"):
            identity = item["identity"]
            ocr = " ".join(str(x["text"]) for x in identity["ocr"])
            line += f" | {identity['product'] or 'unknown'} | Q: {identity['visible_words'][:24]} | OCR: {ocr[:24]}"
        legend.append((line, color))
    image = Image.new("RGB", (540, 265 + 16 * len(legend)), (24, 27, 32))
    image.paste(Image.fromarray(pixels))
    draw = ImageDraw.Draw(image)
    for label, box, color in boxes:
        draw.rectangle(box, outline=color)
        draw.text(box[:2], label, fill=color)
    if drawer and drawer["fit_valid"]:
        start = np.asarray(drawer["handle_world"])
        world = np.array([start, start + .07 * np.asarray(drawer["outward_unit"])])
        camera = np.linalg.solve(transform[:3, :3], (world - transform[:3, 3]).T)
        if np.all(camera[2] > 0):
            uv = intrinsics @ camera
            xy = (uv[:2] / uv[2]).T
            xy[:, 0] = rgb.shape[1] - 1 - xy[:, 0]
            a, b = [tuple(map(float, point)) for point in xy]
            draw.line([a, b], fill="white", width=2)
            draw.ellipse((b[0]-2, b[1]-2, b[0]+2, b[1]+2), fill="white")
            draw.text((267, 24), "White tip: outward direction (7 cm)", fill="white")
    draw.text((267, 5), view + " | predicted instances", fill="white")
    for n, (line, color) in enumerate(legend):
        draw.text((4, 260 + 16*n), line.encode("ascii", "replace").decode(), fill=color)
    image.save(path)


def measure_case(case, obs, sensor, grasp, overlays):
    task = case["task"].removesuffix("_t0")
    core = TASKS[case["task"]]
    queries = list(dict.fromkeys((*BASIC[task], *core, *(("milk",) if task in ("object", "long") else ()))))
    result = {"task": task, "views": {}, "core_detected": False}
    sensor.reset()
    for view in VIEWS:
        started = time.perf_counter()
        scene = sensor.analyze(obs, queries + (["gripper finger"] if view == "wrist" else []), view=view)
        elapsed = time.perf_counter() - started
        if (scene["backend"] != BACKEND or scene["view"] != view or scene["step"] != 0
                or scene["shape_hw"] != [256, 256] or obs["images"][view].shape[:2] != (256, 256)):
            raise ValueError(f"Unexpected {case['id']} {view} frame or backend")
        items = {it["id"]: it for it in scene["instances"]}
        if len(items) != len(scene["instances"]):
            raise ValueError("Duplicate instance IDs on one view")
        for item in items.values():
            mask = decode_mask(item["mask"])
            if mask.shape != (256, 256) or pixel_box(mask) != item["bbox"]:
                raise ValueError(f"Misaligned mask or box in {case['id']} {view}")
        selected = {q: scene["labels"][q]["id"] for q in queries}
        readings = [{"id": i["id"], "categories": i["categories"], **i["identity"]}
                    for i in items.values() if "identity" in i]
        result["views"][view] = {"shape_hw": scene["shape_hw"], "masks_valid": True, "instances": len(items),
                                 "selected": selected, "readings": readings, "seconds": elapsed,
                                 "stage_timing": scene["timing"], "model_usage": scene.get("model_usage", []),
                                 "geometry_evidence": {q: scene["labels"][q]["evidence"] for q in core
                                                       if q in scene["labels"] and q not in PRODUCTS
                                                       and "evidence" in scene["labels"][q]}}
        drawer = None
        if view == "agentview":
            required = (*core, "basket") if task in ("object", "long") else core
            ids = [selected[q] for q in required]
            result["core_detected"] = (all(i in items and geometry.center(items[i]) is not None for i in ids)
                                       and len(set(ids)) == len(ids))
            if task == "goal":
                drawer = result["drawer"] = drawer_result(list(items.values()), ids[0])
            else:
                for query in core:
                    item = items.get(selected[query])
                    if item is None:
                        continue
                    pts = geometry.points(item)
                    if len(pts) >= 32:
                        start = time.perf_counter()
                        poses = grasp.candidates(pts)
                        result["grasp"] = {"target": query, "id": item["id"], "point_count": len(pts),
                                           "poses": len(poses), "seconds": time.perf_counter()-start,
                                           "best_score": poses[0][1] if poses else None}
                        break
        overlay(obs, scene, drawer, overlays / f"{case['id']}-{view}.png")
    return result


def package_summary(cases):
    output = {}
    for view in VIEWS:
        rows = [item for case in cases.values() for item in case.get("views", {}).get(view, {}).get("readings", [])]
        counts = Counter(r["product"] or "unknown" for r in rows)
        output[view] = {"candidate_observations": len(rows), "calls_by_label": {k: counts[k] for k in (*PRODUCTS, "unknown")},
                        "abstention_fraction": counts["unknown"]/len(rows) if rows else None}
    return output


def run(args):
    index = load_index(args.index)
    if digest(frame_json(index)) != INDEX_SHA:
        raise ValueError("Expected the archived V1 public development index")
    root = args.project.resolve()
    out = args.out.resolve()
    if any(x.casefold() == "course_resource" for x in out.parts):
        raise ValueError("Save the probe outside the course inputs")
    out.mkdir(parents=True, exist_ok=False)
    overlays = out / "overlays"
    overlays.mkdir()
    cases = {}
    report = {"schema": SCHEMA, "backend": BACKEND, "frame_index_sha256": INDEX_SHA, "cases": cases,
              "passed": False, "independently_scored_mask_accuracy": None}
    gpu = GpuSampler(True)
    finished = False
    try:
        client = VisionClient(port=args.port)
        fp = client.health()["provider_fingerprint"]
        sensor = PinnedVision(client, fp)
        vision = sensor.verify(out / "provider.json")
        grasp = GraspClient()
        inherited = args.v1_lock or args.archives / "logs/runtime-lock.json"
        runtime = runtime_snapshot(root, inherited, vision, fp, args.port, grasp)
        save(out/"runtime.json", runtime)
        report.update(provider_fingerprint=fp, runtime_sha256=sha256(canonical(runtime)).hexdigest())
        gpu.start()
        with ExitStack() as opened:
            archives = {}
            for row in index["cases"]:
                if row["id"] not in STARTS[row["task"].removesuffix("_t0")]:
                    continue
                name = row["archive"]
                if name not in archives:
                    archives[name] = opened.enter_context(source(args.archives, name))
                cases[row["id"]] = measure_case(row, observation(archives[name], row), sensor, grasp, overlays)
                save(out/"gpu-preflight.json", report)
        sensor.verify()
        grasp.verify_stack(runtime["grasp"]["metadata"]["gripper_config"], GRASP_FILES, previous=runtime["grasp"])
        gpu.get()
        finished = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["gpu"] = gpu.stop()
        report["package_decisions"] = package_summary(cases)
        report["checks"] = passed_checks(cases, report["gpu"])
        report["passed"] = finished and all(report["checks"].values())
        save(out/"gpu-preflight.json", report)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True, help="V2 root with models/, tools/ and runtime/")
    p.add_argument("--archives", type=Path, required=True, help="V1 root or local V1 development tars")
    p.add_argument("--index", type=Path, required=True, help="Previously frozen public-start index")
    p.add_argument("--v1-lock", type=Path, help="Inherited simulator/assets lock, default: V1/logs/runtime-lock.json")
    p.add_argument("--out", type=Path, required=True, help="New directory for two receipts and diagnostic overlays")
    p.add_argument("--port", type=int, default=18772)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    result = run(args)
    print(args.out/"gpu-preflight.json", result["checks"], flush=True)
    raise SystemExit(0 if result["passed"] else 2)
