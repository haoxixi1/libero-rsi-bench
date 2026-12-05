"""Run regression at the actual staged runtime entry point with no simulated episodes or provider calls."""
from pathlib import Path
import hashlib
import json
import os
import sys
import unittest


def main(branch,tag):
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here))
    from engineering_v5 import init
    release,common=init(branch,tag)
    os.environ["V3_REPLAY"]=str(branch.parent/"agent-rsi-v3/releases/53b4238ce251/replay")
    older=branch.parent/"agent-rsi-v2/logs/gpu-20261201-2019"
    fixture=branch/"evidence/legacy-public-s23"
    for name,path in {
        "S24_PICK_ARCHIVE":older/"s22-targeted/20261202-s22-four.tar.gz",
        "S24_BOWL_TRIAL":fixture/"first-start-and-combined-report/trials/1",
        "S24_SOUP_TRIAL":fixture/"remaining-two/trials/2",
        "S24_DRAWER_EVIDENCE":release/"layout/tools/evidence",
        "S25_DRAWER_EVIDENCE":release/"layout/tools/evidence",
        "S25_PUBLIC_EIGHT":release/"layout/course_cache/agent-rsi/plan-a-20261202/s24-eight-public/episodes/trials",
    }.items():
        if path.exists():
            os.environ[name]=str(path)
    from runtime_v5 import install,SIGNATURES
    cls,docs=install()
    import inspect
    import feedback_v4
    import policy_review_v2 as review
    import policy_v2, rsi_engine_v2, proposal_v4, feedback_v5
    if len(docs)!=len(review.METHODS) or {s.split("(")[0] for s in docs}!=set(review.METHODS):
        raise ValueError("DSL signature and documentation differ")
    if feedback_v4.SKILLS!=docs or proposal_v4.compact is not feedback_v5.compact or rsi_engine_v2.Recorder is not feedback_v5.PublicFailureRecorder:
        raise ValueError("Formal and online engineering entry points diverged")
    for name,(_,params) in SIGNATURES.items():
        if tuple(inspect.signature(getattr(cls,name)).parameters)[1:]!=params:
            raise ValueError("Incorrect accepted skill signature: "+name)
    from rsi_store_v2 import immutable,encode
    names=("can_grip_test_v5","bowl_test_v5","basket_v5_test","scene_memory_test_v5","feedback_tests","test_option_a","test_skills_v2","test_v3","test_s25_drawer","test_s24_pick")
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    info={"release":tag,"tests":result.testsRun,"skipped":[str(x) for x in result.skipped],
          "passed":result.wasSuccessful(),"public_tools":sorted(docs),"simulator_resets":0}
    if not result.wasSuccessful():
        raise ValueError("New release failed regression")
    immutable(release/"offline.json",encode(info).encode())
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
