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
    if label != "formal" or branch.name != "agent-rsi-v6":
        raise ValueError("Unexpected cache scope")
    previous = branch.parent / "agent-rsi-v3"
    v5 = branch.parent / "agent-rsi-v5"
    root = branch.parent / "agent-rsi-v2"
    sys.path.insert(0, str(v5 / "releases/8b9c6b3e7664/layout/tools/agent_rsi_v2"))
    from providers.grasp import GraspClient
    from rsi_store_v2 import immutable, encode
    archive = v5 / "archives/AIR5023-v5-final-afe82a1707d9.json"
    pinned_archive = "5434bbda61aa6d04e42629f88c896b7c48829cde757787d9ab8d495891ba1501"
    if json.loads(archive.read_bytes())["sha256"] != pinned_archive:
        raise ValueError("Previously sealed V5 archive identity changed")
    known = json.loads((v5 / "evidence/cache-formal.json").read_bytes())["metadata"]
    client = GraspClient(5559, timeout_ms=2200)
    meta = client._request({"action":"metadata"})
    if known != meta:
        raise ValueError("Existing model identity mismatch")
    old = v5 / "formal/grasp-pairs.sqlite"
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
              "previous":str(old),"new":str(new),"rows_on_start": count, "metadata":known,"archived_v5":pinned_archive}
    immutable(receipt, encode(result).encode())
    return result


if __name__ == "__main__":
    print(json.dumps(switch(Path(sys.argv[1]).resolve(), sys.argv[2])))
