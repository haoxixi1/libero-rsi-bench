"""Move only the project's pinned GraspGen server to the next empty evidence cache."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time


def switch(branch, label):
    if label not in {"engineering", "formal"}:
        raise ValueError(label)
    previous = branch.parent / "agent-rsi-v3"
    root = branch.parent / "agent-rsi-v2"
    sys.path.insert(0, str(previous / "releases/53b4238ce251/layout/tools/agent_rsi_v2"))
    from providers.grasp import GraspClient
    from rsi_store_v2 import immutable, encode
    archive = previous / "v4/archives/AIR5023-v4-final-8e631e92203b.json"
    pinned_archive = "97c87be90433f9725ddd14876c50f0e46477c62d87145c610fe9f377a97a523b"
    if json.loads(archive.read_bytes())["sha256"] != pinned_archive:
        raise ValueError("Previous campaign archive differs from the verified Windows copy")
    known = json.loads((previous / "v4/evidence/cache-switch.json").read_bytes())["after_metadata"]
    client = GraspClient(5559, timeout_ms=2200)
    meta = client._request({"action":"metadata"})
    if known != meta:
        raise ValueError("Existing model identity mismatch")
    old = previous / "v4/evidence/grasp-pairs.sqlite" if label == "engineering" else branch / "engineering/grasp-pairs.sqlite"
    new = branch / label / "grasp-pairs.sqlite"
    new.parent.mkdir(parents=True, exist_ok=True)
    records = branch / "evidence"
    receipt = records / ("cache-" + label + ".json")
    args = [str(root / "runtime/grasp/bin/python"), "-B", "-u", str(previous / "providers/seeded_grasp_server.py"),
            "--config", str(root / "models/adithyamurali/GraspGenModels/checkpoints/graspgen_franka_panda.yml"),
            "--port", "5559", "--cache"]
    def processes(path):
        out = []
        for entry in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                actual = [os.fsdecode(a) for a in entry.read_bytes().split(b"\0") if a]
            except OSError:
                continue
            if actual == args + [str(path)]:
                out.append(entry.parent)
        return out
    if receipt.exists() and len(processes(new)) == 1:
        result = json.loads(receipt.read_bytes())
        if result["rows_on_start"] != 0 or result["metadata"] != known:
            raise ValueError("Invalid existing cache-switch receipt")
        return result
    candidates = processes(old)
    if len(candidates) != 1 or new.exists():
        raise ValueError("Unexpected project GraspGen process or pre-existing destination cache")
    proc = candidates[0]
    cwd = (proc / "cwd").resolve()
    if cwd != (root / "sources/GraspGen-2dd8852e").resolve():
        raise ValueError("Project process directory mismatch")
    env = dict(pair.split(b"=",1) for pair in (proc / "environ").read_bytes().split(b"\0") if b"=" in pair)
    def start(cache):
        log = branch / "logs" / ("grasp-" + label + ".log")
        with log.open("ab") as stream:
            return subprocess.Popen(args+[str(cache)], cwd=cwd, env=env, stdout=stream, stderr=stream,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
    def ready(child):
        for _ in range(60):
            if child.poll() is not None:
                raise RuntimeError("GraspGen failed to start")
            try:
                if client._request({"action":"metadata"}) != known:
                    raise ValueError("Model signature changed after switching")
                return
            except TimeoutError:
                time.sleep(.4)
        raise TimeoutError("GraspGen startup timed out")
    os.kill(int(proc.name), signal.SIGTERM)
    for _ in range(100):
        if not proc.exists() or (proc / "stat").read_text().split(") ")[1].startswith("Z"):
            break
        time.sleep(.1)
    else:
        raise RuntimeError("Prior project GraspGen did not exit")
    child = start(new)
    try:
        ready(child)
        con = sqlite3.connect(new.as_uri() + "?mode=ro", uri=True)
        try:
            count = con.execute("select count(*) from results").fetchone()[0]
        finally:
            con.close()
        if count:
            raise ValueError("Destination cache was not empty")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=20)
        ready(start(old))
        raise
    result = {"utc":datetime.now(timezone.utc).isoformat(),"old_pid":int(proc.name),"new_pid":child.pid,
              "previous":str(old),"new":str(new),"rows_on_start": count, "metadata":known,"archived_v4":pinned_archive}
    immutable(receipt, encode(result).encode())
    return result


if __name__ == "__main__":
    print(json.dumps(switch(Path(sys.argv[1]).resolve(), sys.argv[2])))
