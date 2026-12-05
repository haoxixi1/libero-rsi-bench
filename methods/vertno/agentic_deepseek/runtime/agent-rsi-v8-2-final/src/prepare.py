"""Create a separate runnable harness, pin its input, and validate nullable variant metadata."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent/"agent-rsi/sources/libero-rsi-bench"
FIXED = ROOT/"course-fixed"
SOURCE = "6085c0694da011bb8a72c562ab6e79cff7001ea5bfafb9722bedbbee018c33ee"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    src = REPO/"harness/env_adapter.py"
    wanted = FIXED/"harness/env_adapter.py"
    patch = ROOT/"src/course-difficulty.patch"
    assert digest(src) == SOURCE, "Course source revision differs"
    FIXED.mkdir(parents=True, exist_ok=True)
    if not wanted.exists():
        shutil.copytree(REPO/"harness", FIXED/"harness", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("protocol",):
        link = FIXED/name
        if not link.exists():
            link.symlink_to(REPO/name, target_is_directory=True)
    if digest(wanted) == SOURCE:
        for flags in (["--check"], []):
            subprocess.run(["git","apply", *flags, str(patch)], cwd=FIXED, check=True)
    expected = src.read_bytes().replace(b'int(item.get("difficulty_level", 0))', b'int(item.get("difficulty_level") or 0)')
    assert wanted.read_bytes() == expected
    sys.path.insert(0, str(FIXED))
    from harness.env_adapter import LiberoPlusEnvAdapter
    axes = {"camera_visual":["test"], "robot_init_state":["test"], "objects_layout":["test"], "language_instruction":["test"]}
    cases = [([None, 4, "2", 1], [2,3,2]), ([1,None], [1,2,1]), ([None], [1,1,1]), ([1,3], [2,2,2]),
             (["absent", 4], [2,2,2])]
    for values, output in cases:
        rows = [{"category":"test","name":"sample_name","id":i+1,
                 **({} if lv == "absent" else {"difficulty_level":lv})} for i,lv in enumerate(values)]
        host = SimpleNamespace(_get_suite=lambda s:s, _get_task_classification=lambda:{"suite":rows[::-1]},
                               ood_axis_mapping=axes)
        for axis in axes:
            for slot, expected_id in enumerate(output):
                suite, i, row = LiberoPlusEnvAdapter._resolve_ood_variant(host, {"suite":"suite","ood_axis":axis,"variant_slot":slot},
                                                                          {"clean_base_name":"sample"})
                assert suite == "suite" and row["id"] == expected_id and i == expected_id-1
    try:
        LiberoPlusEnvAdapter._resolve_ood_variant(host, {"suite":"suite","ood_axis":"camera_visual"}, {"clean_base_name":"no match"})
    except KeyError:
        pass
    else:
        raise AssertionError("Missing candidates must raise")
    report = {"original_sha256":digest(src), "patched_sha256":digest(wanted), "patch_sha256":digest(patch),
              "original_commit":"b452ab36fb758ddd4f8374e563e69dbdafe6c83c", "synthetic_resolutions":60, "empty_set_test":True}
    (ROOT/"results").mkdir(exist_ok=True)
    out = ROOT/"results/course-patch.json"
    content = json.dumps(report, indent=2)+"\n"
    if out.exists():
        assert out.read_text() == content
    else:
        out.write_text(content)
    print(report, flush=True)

if __name__ == "__main__":
    main()
