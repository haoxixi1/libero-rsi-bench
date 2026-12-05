"""Build a public-only regression fixture outside the clean V4 study."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile


def main(original, out):
    release = original / "releases/53b4238ce251/layout/tools/agent_rsi_v2"
    sys.path.insert(0, str(release))
    from rsi_store_v2 import Ledger
    from evolution_v3 import load_bindings
    parent = original / "v31/runs/formal-v3"
    with closing(Ledger(parent, readonly=True)) as source:
        state = source.get_state()
        selected = []
        for task, ids in state["plan"]["probe"].items():
            selected.extend(source.matched("baseline", task, ids))
        selected.extend(source.matched("r05p", "object", state["plan"]["probe"]["object"]))
        if len(selected) != 40 or len(set(r["id"] for r in selected)) != 40 or any(r["status"] != "scored" for r in selected):
            raise ValueError("Expected forty genuine scored public measurements")
        out.mkdir(parents=True, exist_ok=False)
        with closing(Ledger(out)) as dest:
            for row in selected:
                trial = str(row["id"])
                shutil.copytree(parent / "trials" / trial, out / "trials" / trial)
                sqlrow = source.db.execute("select * from trials where id=?", (row["id"],)).fetchone()
                fields = list(sqlrow.keys())
                dest.db.execute("insert into trials (" + ",".join(fields) + ") values (" + ",".join(["?"] * len(fields)) + ")", tuple(sqlrow))
            dest.db.commit()
            ref = {"bundle": state["baseline"], "p": "baseline", "v": "baseline"}
            dest.save_state({"plan": {"probe": state["plan"]["probe"]}, "rounds": [], "pool": {t: [ref] for t in state["plan"]["probe"]}})
        old_seed = json.loads((parent / "proposals/seed/prompt.json").read_bytes())
        metadata = {"tasks": old_seed["tasks"], "baseline": state["baseline"], "sources": load_bindings(parent, state["baseline"])[1],
                    "scope": "offline qualification only, 32 public baseline and eight public object R5 measurements, no validation records"}
        (out / "fixture.json").write_text(json.dumps(metadata), encoding="utf8")
    with tarfile.open(out.with_suffix(".tar.gz"), "w:gz", compresslevel=2) as tar:
        for f in sorted(out.rglob("*")):
            if f.is_file() and not f.name.endswith(("-shm", "-wal", ".lock")):
                tar.add(f, arcname=f.relative_to(out), recursive=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
