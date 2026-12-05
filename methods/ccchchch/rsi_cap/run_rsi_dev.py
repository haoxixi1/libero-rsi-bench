"""Reproduce published RSI dev tasks with the frozen code and a prepared CaP runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess


METHOD = Path(__file__).resolve().parent
ROOT = METHOD.parents[2]
PILOT_TASKS = ("spatial_t0", "object_t0", "goal_t0", "long_t0")
SUITES = {
    1: ("rsi_round1", PILOT_TASKS),
    2: ("rsi_round2", PILOT_TASKS),
    3: ("rsi_round3", ("spatial_t0",)),
    4: ("rsi_round4_can", ("object_t0",)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=SUITES, dest="rounds", nargs="+", default=[3, 4])
    parser.add_argument("--gpus", metavar="ID", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", type=Path, help="New output directory (default: method-local runs/reproduction)")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("GPU indices must be distinct nonnegative integers")
    if len(set(args.rounds)) != len(args.rounds):
        parser.error("Each round may be requested once")

    runtime = Path(os.environ.get("CAP_HOME", ROOT / "third_party/cap-env")).resolve()
    for required in ("env/bin/python", "vision/bin/python", "config/config.yaml",
                     "data/grounding-dino-tiny/model.safetensors"):
        if not (runtime / required).is_file():
            parser.error(f"Missing {runtime / required}. See {METHOD / 'README.md'}")
    jobs = []
    for number in args.rounds:
        name, tasks = SUITES[number]
        policy = METHOD / "baselines" / name
        for line in (policy / "frozen.sha256").read_text().splitlines():
            sha, filename = line.split(maxsplit=1)
            if hashlib.sha256((policy / filename).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Frozen file changed: {name}/{filename}")
        jobs.extend((number, policy, task) for task in tasks)

    output = (args.out or METHOD / "runs/reproduction").resolve()
    output.mkdir(exist_ok=False, parents=True)

    def run_shard(index, gpu):
        for number, policy, task in jobs[index::len(args.gpus)]:
            dest = output / f"round{number}_{task}"
            dest.mkdir()
            env = dict(os.environ, CAP_HOME=str(runtime), LIBERO_CONFIG_PATH=str(runtime / "config"),
                       CAP_REVIEW_DIR=str(dest / "review"), CUDA_VISIBLE_DEVICES=str(gpu),
                       MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                       HF_HOME=str(runtime / "hf-cache"), HF_HUB_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       PYTHONPATH=os.pathsep.join([str(METHOD), str(policy), str(ROOT)]))
            magick = runtime / "magick"
            if (magick / "lib").is_dir():
                env["MAGICK_HOME"] = str(magick)
                env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(magick / "lib"), env.get("LD_LIBRARY_PATH"))))
            command = [str(runtime / "env/bin/python"), "-u", "harness/evaluate.py", "--split", "dev",
                       "--env-backend", "libero", "--perception-mode", "rgbd_projection",
                       "--policy-class", "rsi_policy:CapPolicy", "--tasks", task, "--save-keyframes", "--out", str(dest)]
            if number in (1, 2):
                command.extend(["--limit", "2"])
            print(f"GPU {gpu} running round {number}, {task}. Results: {dest}", flush=True)
            with (dest / "evaluate.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(run_shard, i, gpu) for i, gpu in enumerate(args.gpus)]
        for job in futures:
            job.result()


if __name__ == "__main__":
    main()
