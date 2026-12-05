"""Check the actual previously rejected programs and feedback under the same V8.1 implementation."""
from hashlib import sha256
import json
from run_v8 import ROOT,setup


def validate():
    setup()
    from audit_v7 import read_rows
    from compare import execution
    from policy_language import load,review
    from model_v7 import write
    old=ROOT.parent/"agent-rsi-v8"
    checked={}
    for branch in ("rsi-01-object","rsi-02-long"):
        for name in ("first-draft.py","static-repaired.py"):
            source=(old/"model"/branch/name).read_text()
            load(source)
            checked[branch+"/"+name]=sha256(review(source).encode()).hexdigest()
    program="""def run(api, skills, task_meta):
    entries = []
    for _, key in [(1, ' B '), (2, ' A ')]:
        entries.append(str(key).strip().lower().split()[0])
    entries.sort(key=lambda x: x)
    entries = sorted(entries, reverse=True)
    return entries
"""
    assert load(program)(None,None,{})==["b","a"]
    ids=["dev_051","dev_058","dev_064"]
    folder=old/"runs/agent"
    result=execution(folder,read_rows(folder,ids))
    first=[row for row in result[ids[0]]["tool_calls"] if row["operation"]=="open_drawer"][0]
    assert first["arguments"]=={"travel_m":.22,"pull_steps":3} and first["status"]=="environment_ended_before_tool_return"
    receipts={e:[v for r in result[e]["tool_calls"] for v in r.get("motion_residuals",[]) if v["phase"].startswith("drawer_contact")]
              for e in ids[1:]}
    for samples in receipts.values():
        assert samples and all(27<s["position_error_mm"]<31 and s["actual_world_m"] and s["target_world_m"] and s["jaw_opening_mm"]>0 for s in samples)
    write(ROOT/"results/preflight.json",{"compiled_historical_programs":checked,"type_methods_and_reassignment":"passed",
          "successful_entry":first,"failed_drawer_observations":receipts})
    print("Four historical programs accepted. All three old receipt regressions checked.")


if __name__=="__main__":
    validate()
