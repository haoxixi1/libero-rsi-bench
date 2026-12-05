"""Freeze, annotate, predict and score development start frames without starting LIBERO."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time

from gate_a_frames import PHASES, TASKS, build_index, canonical, digest, drawer_reference, load_index, observation, read, save, source
from gate_a_score import score


def public_cases(index, split):
    return [r for r in index["cases"] if r["split"] == split]


def annotate(index, split, out, archives, images_dir):
    """Export clean views. The template is incomplete until a human inspects each image."""
    if out.exists():
        raise FileExistsError("Use a fresh output to protect existing human annotations")
    result = {"schema": "air5023-independent-labels-v2", "frame_index_sha256": digest(canonical(index)),
              "split": split, "blind_source": "unreviewed_template", "cases": {}}
    with ExitStack() as stack:
        opened = {n: stack.enter_context(source(archives, n)) for n in PHASES} if images_dir else {}
        for r in public_cases(index, split):
            targets = {k: {"visibility": None, "bbox": None} for k in TASKS[r["task"]]}
            row = {"targets": targets, "milk_boxes": None}
            if r["task"] == "goal_t0":
                row["drawer"] = {"visibility": None, "handles_low_to_high": None, "outward_unit": None}
            result["cases"][r["id"]] = row
            if images_dir:
                from PIL import Image
                import numpy as np
                obs = observation(opened[r["archive"]], r)
                dest = images_dir / r["id"]
                dest.mkdir(parents=True, exist_ok=True)
                for v,img in obs["images"].items():
                    Image.fromarray(img).save(dest / (v + ".png"))
                # A human can recover a signed drawer normal independently from public depth.
                np.savez_compressed(dest / "public_fixed_rgbd.npz", metric_depth=obs["depth"]["agentview"],
                                    K=obs["camera_intrinsics"]["agentview"], T=obs["camera_extrinsics"]["agentview"])
    save(out, result)


def compact(scene, task):
    instances = scene["instances"]
    result = {"instances": [{k: item[k] for k in ("id", "label", "bbox", "score")} for item in instances],
              "labels": {q: {k: scene["labels"][q][k] for k in ("id", "status")} for q in TASKS[task]},
              "timing": scene.get("timing", {})}
    if scene["view"] == "agentview" and task == "goal_t0":
        from providers.grasp_geometry import center, drawer_geometry, matches
        handles = [i for i in instances if matches(i, "drawer handle")]
        cabinets = [i for i in instances if matches(i, "cabinet")]
        ordered = sorted((float(center(i)[2]), i["id"]) for i in handles if center(i) is not None)
        fits = [fit for cabinet in cabinets if (fit := drawer_geometry(handles, cabinet)) is not None]
        result["drawer"] = {"handles_low_to_high": [i for _, i in ordered], "outward_unit": None}
        if len(fits) == 1 and fits[0].handle["id"] == result["labels"]["middle drawer handle"]["id"]:
            result["drawer"]["outward_unit"] = fits[0].outward.tolist()
    return result


def predict(args, index):
    import numpy as np
    from providers.vision import VisionClient
    from rsi_engine_v2 import GpuSampler
    from skills_v2 import BASIC
    client = VisionClient(port=args.port)
    provider = client.health()
    fingerprint = provider.get("provider_fingerprint")
    if not fingerprint or fingerprint != args.provider:
        raise ValueError("The live service fingerprint and the preregistered one must agree")
    header = {"schema": "air5023-start-predictions-v2", "split": args.split,
              "frame_index_sha256": digest(canonical(index)), "backend": provider["backend"],
              "provider_fingerprint": fingerprint, "views": ["agentview", "wrist"]}
    results = read(args.out) if args.out.exists() else {**header, "cases": {}, "runtime": {}}
    if any(results.get(k) != v for k,v in header.items()):
        raise ValueError("Would mix different providers, views, splits or source frames")
    rows = public_cases(index, args.split)
    if not set(results["cases"]).issubset({r["id"] for r in rows}):
        raise ValueError("Unexpected existing prediction outside requested cohort")
    if len(rows) == len(results["cases"]) and results.get("complete") is True:
        return
    gpu = GpuSampler("mock" not in fingerprint.lower())
    gpu.start()
    try:
        with ExitStack() as stack:
            opened = {n: stack.enter_context(source(args.archives, n)) for n in PHASES}
            for r in rows:
                if r["id"] in results["cases"]:
                    continue
                obs = observation(opened[r["archive"]], r)
                client.reset()
                started = time.perf_counter()
                case = {}
                for v in header["views"]:
                    task = r["task"]
                    words = BASIC[task.removesuffix("_t0")] + TASKS[task] + (("gripper finger",) if v == "wrist" else ())
                    scene = client.analyze(obs, list(dict.fromkeys(words)), view=v)
                    if (scene["backend"] != header["backend"] or scene["view"] != v
                            or scene.get("provider_fingerprint") != fingerprint):
                        raise ValueError("Model identity or camera changed during prediction")
                    case[v] = compact(scene, r["task"])
                case["seconds"] = time.perf_counter() - started
                results["cases"][r["id"]] = case
                save(args.out, results)
    finally:
        telemetry = gpu.stop()
        current = client.health().get("provider_fingerprint")
        if current != fingerprint:
            raise RuntimeError("Provider changed during the cohort")
        if telemetry:
            peak = results["runtime"].get("sampled_peak_gpu_mib", 0)
            results["runtime"]["sampled_peak_gpu_mib"] = max(peak, telemetry["peak_used_mib"])
        elapsed = [c["seconds"] for c in results["cases"].values()]
        if elapsed:
            p50,p95 = np.percentile(elapsed, [50,95])
            results["runtime"].update(two_view_p50_s=float(p50), two_view_p95_s=float(p95))
        results["complete"] = len(rows) == len(results["cases"])
        save(args.out, results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    drawer = cmds.add_parser("drawer-reference", help="Report an independent normal from four human-selected public pixels")
    drawer.add_argument("--rgbd", type=Path, required=True)
    drawer.add_argument("--face-pixels", type=int, nargs=6, required=True, metavar=("U1","V1","U2","V2","U3","V3"))
    drawer.add_argument("--handle-pixel", type=int, nargs=2, required=True, metavar=("U","V"))
    for name in ("index", "annotation-template", "predict", "score"):
        sub = cmds.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        if name != "index":
            sub.add_argument("--index", type=Path, required=True)
        if name != "score":
            sub.add_argument("--archives", type=Path, required=True)
        if name in ("annotation-template", "predict"):
            sub.add_argument("--split", choices=["tune", "audit"], required=True)
        if name == "annotation-template":
            sub.add_argument("--images-dir", type=Path)
        elif name == "predict":
            sub.add_argument("--port", type=int, default=18772)
            sub.add_argument("--provider", required=True, help="Frozen fingerprint from the real vision service")
        elif name == "score":
            sub.add_argument("--predictions", type=Path, required=True)
            sub.add_argument("--labels", type=Path, required=True)
    args = p.parse_args()
    if args.command == "drawer-reference":
        import numpy as np
        with np.load(args.rgbd, allow_pickle=False) as data:
            face = [args.face_pixels[i:i+2] for i in range(0,6,2)]
            normal = drawer_reference(data["metric_depth"],data["K"],data["T"],face,args.handle_pixel)
        print(canonical(normal).decode())
        return
    if args.command == "index":
        save(args.out, build_index(args.archives))
        return
    index = load_index(args.index)
    if args.command == "annotation-template":
        annotate(index, args.split, args.out, args.archives, args.images_dir)
    elif args.command == "predict":
        predict(args, index)
    else:
        report = score(index, read(args.predictions), read(args.labels))
        save(args.out, report)
        if not report["passed"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
