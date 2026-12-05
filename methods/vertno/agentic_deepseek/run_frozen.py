"""Stage the original matched policies and run the pinned LIBERO final evaluator on a prepared Linux host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
RSI = HERE.parent / "rsi_deepseek"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stage(work):
    if work.exists() and any(work.iterdir()):
        raise SystemExit("prepare requires an empty work directory.")
    shutil.copytree(HERE / "runtime", work, dirs_exist_ok=True)
    target = work / "agent-rsi-v8-2-final"
    shutil.copytree(RSI / "optimizer/v81", work / "agent-rsi-v8-1-rsi/src")
    shutil.copyfile(RSI / "optimizer/v82/training.py", target / "src/training.py")
    shutil.copytree(work / "agent-rsi/sources/libero-rsi-bench/protocol", target / "course-fixed/protocol")
    for src, dst in [(HERE / "policies/frozen.json", work / "agent-rsi-v8-1/model/agent.json"),
                     (RSI / "policies/frozen.json", work / "agent-rsi-v8-1-rsi/model/retained-modules.json")]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    (target / "results").mkdir(exist_ok=True)
    frozen = json.loads((RSI / "evidence/comparison/freeze.json").read_bytes())
    if sha(work / "agent-rsi-v8-1/model/agent.json") != frozen["agent"] or sha(work / "agent-rsi-v8-1-rsi/model/retained-modules.json") != frozen["rsi"]:
        raise ValueError("Frozen policy hash mismatch")
    for folder, manifest_dir, prefix in [
        ("agent-rsi-v5","8b9c6b3e7664","layout/tools/agent_rsi_v2"),("agent-rsi-v6-2","b6faf0a1ee8e","")]:
        d = work / folder / "releases" / manifest_dir
        manifest = d / "manifest.json"
        if not sha(manifest).startswith(manifest_dir):
            raise ValueError("Release manifest mismatch")
        for name, expected in json.loads(manifest.read_bytes()).items():
            if sha(d / prefix / name) != expected:
                raise ValueError(f"Release checksum mismatch: {name}")
    print("Staged and verified the two policy bundles and both release manifests in", work)

def evaluate(work, action):
    if not sys.platform.startswith("linux"):
        raise SystemExit("freeze and run require the Linux simulator environment. prepare is cross-platform.")
    final = work / "agent-rsi-v8-2-final"
    if not (final / "course-fixed/protocol/splits.lock.json").is_file():
        raise SystemExit("Run prepare on this work directory first.")
    # The archived bootstrap used an AutoDL absolute prefix. Relocate only the paths in memory.
    sys.path.insert(0, str(work / "agent-rsi-v7/src"))
    import bootstrap_v7
    bootstrap_v7.BASE = work
    bootstrap_v7.V7 = work / "agent-rsi-v7"
    bootstrap_v7.V6 = work / "agent-rsi-v6-2"
    sys.path.insert(0, str(final / "src"))
    import sealed
    if action == "freeze":
        if (final / "results/sealed-freeze.json").exists():
            raise SystemExit("This work directory already has a freeze; run it or prepare a fresh directory.")
        actual = sealed.freeze(sealed.RETAINED)
        expected = json.loads((RSI / "evidence/comparison/freeze.json").read_bytes())
        if any(actual[k] != expected[k] for k in ("agent", "rsi", "modules")):
            raise ValueError("Frozen task modules do not match the submitted comparison.")
        # The signed hotfix changed the evaluator/logger during the historical test. A new run uses the final code throughout.
        hotfix = json.loads((RSI / "evidence/comparison/technical-fix-a02.json").read_bytes())
        if actual["shared_stack"] != hotfix["current_stack"]:
            raise ValueError("Live import/service configuration differs from the submitted final stack.")
        print("Both policy bundles and the runtime code/configuration match the archived final version.")
        return
    if not (final / "results/sealed-freeze.json").is_file():
        raise SystemExit("Run freeze on the prepared tree before run.")
    import fcntl
    import summarize
    with (final / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sealed.sealed()
        summarize.main()
    print("The native results are in", final / "results/official-format")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare","freeze","run"))
    ap.add_argument("--work", required=True, type=Path)
    args = ap.parse_args()
    work = args.work.expanduser().resolve()
    if work == HERE.parent or work.is_relative_to(HERE.parent):
        ap.error("Choose a separate work directory for generated results.")
    if args.action == "prepare":
        stage(work)
    else:
        evaluate(work, args.action)

if __name__ == "__main__":
    main()

