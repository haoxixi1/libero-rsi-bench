"""Load the patched benchmark first and mount the shared final overlay on the pinned V8.2 stack."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT.parent/"agent-rsi-v8-2"
sys.path.insert(0, str(ROOT/"course-fixed"))
import harness.env_adapter as adapter

sys.path.insert(0, str(PREV/"src"))
import runtime82 as previous
import drawer as original_drawer
from study import BASE, COMMON, V81, digest, read, write, write_once, native
from audit_v7 import read_rows

assert Path(adapter.__file__).resolve() == ROOT/"course-fixed/harness/env_adapter.py"
spec = importlib.util.spec_from_file_location("final_drawer", HERE/"drawer.py")
revised = importlib.util.module_from_spec(spec)
spec.loader.exec_module(revised)


def install():
    original_drawer.install()
    revised.install()


previous.ROOT = ROOT
previous.install = install
PILOT = ["dev_074","dev_071","dev_054","dev_061","dev_051","dev_066","dev_052"]
RETAINED = ROOT.parent/"agent-rsi-v8-1-rsi/model/retained-modules.json"


def run(label, ids, bundle, episodes, tasks, public=()):
    return previous.panel(label, ids, bundle, episodes, tasks, retry=False, public_ids=public)


def dev():
    tasks, rows = native()
    return {e["episode_id"]:e for e in rows if e["split"] == "dev"}, tasks


def pilot():
    data, tasks = dev()
    loc = run("drawer-seven", PILOT, BASE, data, tasks, PILOT)
    out = {}
    for eid, (_, result, events) in read_rows(loc, PILOT).items():
        native_row = result["official"]
        out[eid] = {"native":native_row, "policy_error":result.get("policy_error"),
                    "service_errors":result["process"]["provider_errors"],
                    "options":[(x.get("choice"),x["step"]) for x in events if x["kind"]=="drawer_measured_option"],
                    "segments":[x for x in events if x["kind"]=="drawer_loaded_segment"],
                    "receipts":[x["result"] for x in events if x["kind"]=="drawer_receipt"]}
        print(eid, native_row, flush=True)
    write(ROOT/"results/drawer-seven.json", out)


if __name__ == "__main__":
    pilot()
