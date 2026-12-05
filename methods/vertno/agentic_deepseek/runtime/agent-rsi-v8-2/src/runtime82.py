"""Mount the V8.2 drawer-only overlay on the frozen simulator and provide a resumable panel."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "agent-rsi-v8-1-rsi"
sys.path.insert(0, str(OLD/"src"))
from study import BASE, COMMON, RELEASE, V81, bootstrap_v7, digest, native, read, verify_base, write, write_once
from study import exact_cameras, Ledger, run_batch, save_bindings
from drawer import install

PILOT = ["dev_074", "dev_071", "dev_054", "dev_061", "dev_051"]

def panel(label, ids, bundle, episodes, tasks, retry=False, public_ids=()):
    verify_base()
    install()
    exact_cameras()
    folder = ROOT/"runs"/label
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct episode IDs")
    write(folder/"roster.json", {"ids": ids, "policy_sha256": digest(bundle), "overlay_sha256": digest(ROOT/"src/drawer.py")})
    with closing(Ledger(folder)) as ledger:
        binding = save_bindings(folder, read(bundle))
        state = ledger.get_state()
        if not state or state.get("schema") != "air5023-v3" and ledger.count() == 0:
            state = {"schema": "air5023-v3", "env": {"backend": "libero", "runtime_lock": bootstrap_v7.runtime(RELEASE)},
                     "rounds": [], "active": None, "frozen": None,
                     "circuit": {"blocked": False, "key": None, "consecutive": 0}}
        state["plan"] = {"probe": {task: [eid for eid in public_ids if episodes[eid]["task_key"] == task+"_t0"]
                                   for task in ("spatial", "object", "goal", "long")}}
        ledger.save_state(state)
        rows = run_batch(ledger, state, "baseline", ids, binding, episodes, tasks,
                         SimpleNamespace(mock_frames=False, retry_incomplete=retry))
        if [r["eid"] for r in rows] != ids or any(r["status"] != "scored" for r in rows):
            raise RuntimeError("Incomplete recorded panel: "+label)
    return folder

def drawer_pilot():
    tasks, dev = native()
    episodes = {e["episode_id"]:e for e in dev if e["split"] == "dev"}
    write(ROOT/"results/pilot-plan.json", {"ids": PILOT, "base": digest(BASE), "keep_open": True,
                                          "changes": ["drawer geometry memory", "outward lift", "two measured bar patches"]})
    section = panel("drawer-pilot", PILOT, BASE, episodes, tasks, retry=True, public_ids=PILOT)
    from audit_v7 import read_rows
    from compare import execution
    report = {}
    for eid, row in execution(section, read_rows(section, PILOT)).items():
        report[eid] = {k:row[k] for k in ("standard", "extended", "steps", "macros", "official_success_step")}
        report[eid]["actions"] = [{k:c.get(k) for k in ("operation","step","returned","motion_residuals","macro_before","macro_after")}
                                  for c in row["tool_calls"]]
        print(eid, {k:v for k,v in report[eid].items() if k != "actions"}, flush=True)
    write(ROOT/"results/drawer-pilot.json", report)

if __name__ == "__main__":
    drawer_pilot()
