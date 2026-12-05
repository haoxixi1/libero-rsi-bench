"""The model selection and pass conditions for the single-provider V2 development study."""
from hashlib import sha256
import json
from math import isfinite


BACKEND = "sam3.1-still-ultralytics"
SCHEMA = "air5023-sam31-gpu-preflight-v1"
# Canonical JSON digest of the 100 previously archived public development starts.
INDEX_SHA = "403a17bcbb830a812ad8c6bfe5c1846b9c5af9a8e3b563dd5762590b16c6d2ce"
# V2 diagnostic probes with the two smallest init_state_ids (1 and 3) in each task.
# Their IDs are checked against the pinned group dev reader and the actual Gate B plan.
STARTS = {"spatial": ("dev_001", "dev_003"), "object": ("dev_026", "dev_028"),
          "goal": ("dev_051", "dev_053"), "long": ("dev_076", "dev_078")}
VIEWS = ("agentview", "wrist")
# From reports/agent-rsi/2026-12-01-v2/verified-models-final.json.
VISION_WEIGHTS = {
    "sam31/checkpoint": "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6",
    "reader/gguf": "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211",
    "reader/mmproj": "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
    "ocr_det/inference.onnx": "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1",
    "ocr_rec/inference.onnx": "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
    "ocr_det/inference.yml": "7298d5ead546584af2504d03355f881ac7a7bc0eb1e282d3e159277c1d0af871",
    "ocr_rec/inference.yml": "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
}
GRASP_FILES = {
    "graspgen_franka_panda.yml": "3b666d28ffb91001ddb6ba24a2e0c11458478a986b808b493cf6fa9a987c2abd",
    "graspgen_franka_panda_dis.pth": "e47d703c63b54c2d11fbc1effd43898f251b4147250888541e3b16e9c0d19e1c",
    "graspgen_franka_panda_gen.pth": "0597583b89b322d42ceb4e596967d6ed68d1b56cba4039895909ccd5bdc66eff",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def check_manifest(manifest):
    cfg = manifest.get("settings", {})
    if (manifest.get("schema") != "air5023-vision-lock-v1" or cfg.get("segmentation") != "sam3.1-still"
            or cfg.get("reader") != "managed-llama-server" or cfg.get("input_shape_hw") != [256, 256]
            or cfg.get("retina_masks") is not True or cfg.get("device") not in ("cuda", "cuda:0")):
        raise ValueError("This study requires the SAM 3.1 CUDA provider and the managed 256 x 256 reader")
    for role, expected in VISION_WEIGHTS.items():
        if manifest.get("artifacts", {}).get(role, {}).get("sha256") != expected:
            raise ValueError("The selected vision weight/configuration differs: " + role)


def check_runtime(runtime):
    for key in ("simulator", "assets", "dependencies", "determinism"):
        if not runtime.get(key):
            raise ValueError("Missing runtime-lock field: " + key)
    manifest = runtime.get("vision", {})
    check_manifest(manifest)
    if runtime.get("provider_fingerprint") != "sha256:" + sha256(canonical(manifest)).hexdigest():
        raise ValueError("The selected vision manifest and runtime fingerprint disagree")
    if runtime.get("grasp", {}).get("files") != GRASP_FILES:
        raise ValueError("The runtime must pin the selected GraspGen Franka configuration and checkpoints")
    grasp = runtime["grasp"]
    info = grasp.get("metadata", {})
    if (info.get("gripper_name") != "franka_panda" or not info.get("model_name")
            or not str(info.get("gripper_config", "")).endswith("/graspgen_franka_panda.yml")
            or set(grasp.get("signatures", {})) != set(GRASP_FILES) or grasp.get("port") != 5557):
        raise ValueError("Missing GraspGen service identity or checkpoint signatures")


def passed_checks(cases, gpu):
    keys = {case for ids in STARTS.values() for case in ids}
    complete = set(cases) == keys
    grids = complete and all(
        cases[case].get("task") == task and all(
            cases[case].get("views", {}).get(v, {}).get("shape_hw") == [256, 256]
            and cases[case]["views"][v].get("masks_valid") is True
            and isfinite(cases[case]["views"][v].get("seconds", -1))
            and cases[case]["views"][v].get("seconds", 0) > 0 for v in VIEWS)
        for task, ids in STARTS.items() for case in ids)
    visible = {task: any(cases.get(case, {}).get("core_detected") is True for case in ids)
               for task, ids in STARTS.items()}
    drawer = any(cases.get(case, {}).get("drawer", {}).get("fit_valid") is True for case in STARTS["goal"])
    grasps = any(v.get("grasp", {}).get("poses", 0) > 0 for v in cases.values())
    packages = any(view.get("readings") for v in cases.values() for view in v.get("views", {}).values())
    memory = gpu.get("samples", 0) > 0 and 0 < gpu.get("peak_used_mib", 0) < gpu.get("total_mib", 0)
    return {"all_public_frames_and_masks": grids, **{task + "_core": ok for task, ok in visible.items()},
            "middle_drawer_geometry": drawer, "package_readings": packages, "franka_grasps": grasps,
            "gpu_sampled": memory}


def validate_preflight(report, runtime):
    if report.get("schema")=="air5023-study-freeze-v1":
        from study_freeze import validate_study
        return validate_study(report,runtime)
    if report.get("schema")=="air5023-sam31-preflight-static-and-active-v1":
        from active_preflight import check_combined
        return check_combined(report,runtime)
    check_runtime(runtime)
    if (report.get("schema") != SCHEMA or report.get("provider_fingerprint") != runtime["provider_fingerprint"]
            or report.get("frame_index_sha256") != INDEX_SHA or report.get("backend") != BACKEND
            or report.get("runtime_sha256") != sha256(canonical(runtime)).hexdigest()
            or report.get("passed") is not True or report.get("error")):
        raise ValueError("Expected a completed real SAM 3.1 GPU preflight bound to this exact runtime")
    checks = passed_checks(report.get("cases", {}), report.get("gpu", {}))
    if report.get("checks") != checks or not all(checks.values()):
        raise ValueError("The four-task GPU preflight lacks passing frame, geometry, grasp or GPU evidence")
