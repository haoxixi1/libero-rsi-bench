"""Exercise the original place/spot and candidate entry points on CPU fixtures, without creating an environment."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

def run(branch, tag):
    import numpy as np
    release=branch/"releases"/tag[:12]
    manifest=(release/"manifest.json").read_bytes()
    if sha256(manifest).hexdigest()!=tag:
        raise ValueError("Release mismatch")
    code=release/"layout/tools/agent_rsi_v2"
    sys.path.insert(0,str(code))
    from engineering_v5 import init
    init(branch,tag)
    import runtime_v5
    runtime_v5.install()
    import skills_v2, policy_v2, reason_history, evolution_v3
    from providers.grasp_geometry import Container
    from placement_receipt import instrument, instrument_motion, install, add_to_receipt, NO_PAIR, NO_SINGLE
    from parser_v6 import candidate

    class Grid:
        spot=Container.spot
        def __init__(self,points,strict):
            self.points=points;self.strict=strict
            self.hull=np.array([[0.,0.],[.20,0.],[0.,.20]])
            self.rim_z=.20;self.calls=0
        def candidate_sites(self,radius,occupied=()):
            self.calls+=1
            pts=[(np.array([x,0.]),.1,.1) for x in self.points]
            return pts,{"feasible":len(pts),"grid":len(pts)}

    class Arm:
        def __init__(self,grid,second):
            self.grid=grid;self.second=second
            self.held=SimpleNamespace(track_id="a1",query="alphabet soup",radius=.03,below=(.01,.03),above=.03,
                                      offset=np.zeros(3),kind="can",reference_rotation=None)
            self.obs={"step":0,"eef_pos":np.array([0.,0.,0.]),"eef_quat":[0.,0.,0.,1.]}
            self.names={"a1":"alphabet soup","a2":"basket"};self.release_pending=False
            self.trace=[];self.commands=[];self.surveys=0;self.turns=0
        def _track(self,*args):return {"id":"a2"}
        def _carried(self):return {"id":"a1"}
        def _occupied(self,avoid):return []
        def _container(self,*args):return self.grid
        def _survey_basket(self,*args):
            self.surveys+=1
            return self.second
        def _placement_event(self,tid,stage,reason,**more):
            self.trace.append({"phase":stage,"step":0,"reason":reason,**more})
        def _gap(self,query,reason,*args,**kwargs):
            self.reason=reason
            return False
        def _move(self,goal,*args,**kwargs):
            self.commands.append([kwargs["phase"],np.asarray(goal).tolist()])
            self.turns+=1
            return False

    cases=[("no_geometry",None,None,True),("zero",[],None,True),
           ("17_singles_no_pair",[i*.001 for i in range(17)],None,True),
           ("single_no_reservation",[0.],None,False),("pair_fits",[0.,.15],None,True),
           ("resurvey_then_zero",[0.],[],True),("resurvey_then_pair",[0.],[0.,.15],True)]
    original=skills_v2.Skills.place
    def exercise(method):
        out={}
        for name,pts,again,reserve in cases:
            grid=Grid(pts,again is not None) if pts is not None else None
            other=Grid(again,False) if again is not None else None
            arm=Arm(grid,other); result=method(arm,"a1","a2",reserve_slot=reserve)
            receipt={"operation":"place","arguments":{"reserve_slot":reserve},"end_step":0,"result":result,
                     "reason":getattr(arm,"reason",None),"placement_trace":arm.trace}
            out[name]=({"result":result,"commands":arm.commands,"grid_calls":grid.calls if grid else 0,
                        "resurvey_grid_calls":other.calls if other else 0,"surveys":arm.surveys,
                        "native_reason":receipt["reason"]},
                       add_to_receipt(receipt,getattr(arm,"_v6_last_site_searches",[])))
        return out
    baseline=exercise(original)
    Arm._move=instrument_motion(Arm._move)
    enriched=exercise(instrument(original,(Grid,)))
    if any(baseline[k][0]!=enriched[k][0] for k in baseline):
        raise AssertionError("Underlying path or compute count changed")
    assert enriched["17_singles_no_pair"][1]["reason"]==NO_PAIR
    assert enriched["zero"][1]["reason"]==NO_SINGLE
    assert enriched["no_geometry"][1]["placement"]["single_sites"] is None
    assert enriched["no_geometry"][1]["placement"]["two_slot_found"] is None
    assert enriched["single_no_reservation"][1]["placement"]["two_slot_found"] is None
    assert enriched["pair_fits"][1]["placement"]["two_slot_found"] is True
    assert enriched["resurvey_then_zero"][1]["placement"]["single_sites"]==0
    assert [s["single_sites"] for s in enriched["resurvey_then_pair"][1]["site_searches"]]==[1,2]
    assert enriched["17_singles_no_pair"][1]["placement"]["transport_started"] is False
    assert enriched["pair_fits"][0]["commands"] and enriched["resurvey_then_pair"][0]["commands"]
    assert enriched["pair_fits"][1]["placement"]["transport_started"] is True
    assert enriched["single_no_reservation"][1]["placement"]["transport_started"] is True

    previous=policy_v2.SkillInterface
    install()
    assert issubclass(policy_v2.SkillInterface,previous) and {NO_PAIR,NO_SINGLE}<=reason_history.known_reasons()
    assert reason_history.public_reason(NO_PAIR)==NO_PAIR and reason_history.public_reason(NO_SINGLE)==NO_SINGLE
    folder=branch/"runs/formal-v5/proposals/round-02"
    raw=json.loads((folder/"completion.json").read_bytes())["text"]
    packet=json.loads((folder/"prompt.json").read_bytes())
    par={"task":packet["parent_source"],"helper":packet["bound_helper_source"]}
    _,diff,note=candidate(par,raw,"spatial",{},evolution_v3.candidate)
    assert len(diff)==711 and note["stripped_json_mode_echo"]
    return {"frozen_release":tag,"sha_verified_files":len(json.loads(manifest)),"simulator_resets":0,"paid_requests":0,
            "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"frozen_runtime_r02_diff_sha256":sha256(diff.encode()).hexdigest(),
            "new_reasons_visible_to_runtime":True,"installed_receipt_interface":True,
            "fixture_note":"Actual frozen Skills.place and Container.spot with measured-grid and robot stubs. Commands captured, no simulation.",
            "cases":{k:{"same_return_native_reason_motion_and_grid_call_counts":True,
                        "motion_intents":[c[0] for c in item[0]["commands"]],"grid_searches":item[0]["grid_calls"],
                        "resurvey_grid_searches":item[0]["resurvey_grid_calls"],"observation":item[1]["placement"]}
                     for k,item in enriched.items()}}
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),ensure_ascii=False))
