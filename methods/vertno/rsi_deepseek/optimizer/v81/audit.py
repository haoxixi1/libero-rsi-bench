"""Independently reconcile native ledgers, model packets and the three-stored experiment archive."""
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from hashlib import sha256

from study import ROOT,V81,TASKS,BASE,PLAN,read,write,digest,read_rows,verify_base,native
from packet import obs,facts,compact
from archive_public import upright

def pair_totals(pairs):
    return {k:{
        "agent":sum(v["agent"][k] for v in pairs.values()),"rsi":sum(v["rsi"][k] for v in pairs.values()),
        "gains":[e for e,v in pairs.items() if v["rsi"][k] and not v["agent"][k]],
        "losses":[e for e,v in pairs.items() if v["agent"][k] and not v["rsi"][k]]}
        for k in ("standard","extended")}

def action_evidence(folder, ids):
    out={}
    for eid,(_,row,events) in read_rows(folder,ids).items():
        identified={};entries={};actions=[];draw=[];reads=[];detections=[]
        for event in events:
            kind=event["kind"];cid=event.get("call_id")
            if kind=="identity" and event.get("query") in ("alphabet soup","tomato sauce"):
                identified[event["track_id"]]=event["query"]
            if kind=="v7_call_begin":
                op,args=event["operation"],event["arguments"]
                if op in ("pick","pick_at","place","place_at","look_closer","pull_linear","open_drawer","move_delta","move_to"):
                    tid=args.get("track_id")
                    item={"call":cid,"operation":op,"step":event["step"],"arguments":args,
                          "known_name_at_entry":identified.get(tid) if tid else None,"macro_before":event["macro_before"]}
                    entries[cid]=item;actions.append(item)
            if kind in ("skill_receipt","v7_terminal_close") and cid in entries:
                entries[cid].update(end_step=event["step"],macro_after=event.get("macro_after"),
                    status=event["status"],reason=event.get("reason"))
            if kind=="motion_check" and (event.get("status") not in ("arrived","ok") or event.get("phase","").startswith("drawer") or event.get("phase") in ("release","close_on_target","test_lift","move_to","move_delta")):
                gap=event.get("residual_m")
                draw.append({"step":event["step"],"call":cid,"phase":event["phase"],"status":event["status"],
                             "error_mm":round(1000*gap,2) if isinstance(gap,(float,int)) else None})
            if kind=="inspection_outcome":
                reads.append({k:event.get(k) for k in ("step","call_id","query","requested_side","moved_views","matched_views","status","reason")})
            if kind=="skill_receipt" and event.get("operation")=="detect_3d" and isinstance(event.get("tool_return"),list):
                detections.append({"step":event["step"],"call":cid,"observed":[
                    {k:x.get(k) for k in ("id","label","score","verified_product","middle_handle","front_normal_xy") if k in x}
                    for x in event["tool_return"] if isinstance(x,dict)]})
        out[eid]={"official":row["official"]["success_1_0x"],"actions":actions,"motion_checks":draw,
                  "verified_products_at_end":identified,"wrist_outcomes":reads,"passive_detections":detections}
    return out

def main():
    from diag_r03 import run as diagnose_compiler_equivalence
    diagnose_compiler_equivalence()
    verify_base()
    plan=read(PLAN);training=read(ROOT/"results/training.json")
    dev={r["episode_id"]:r for r in native()[1] if r["split"]=="dev"}
    for t in TASKS:
        previous=[e for e in plan["old_panel_excluded"] if dev[e]["task_key"]==t+"_t0"]
        registered=[e for group in plan["split"][t].values() for e in group]
        states=[dev[e]["init_state_id"] for e in previous+registered]
        assert len(set(states))==len(states) and len(training[t]["ids"])==4
    freeze=read(ROOT/"results/final-freeze.json")
    checked=read(ROOT/"results/initial-freeze.json")
    assert all(digest(ROOT/"src"/p)==h for p,h in checked["writer_and_protocol"].items())
    assert digest(PLAN)==freeze["plan_sha256"]==checked["roster"]
    assert digest(BASE)==freeze["agent_sha256"]
    assert digest(ROOT/"model/retained-modules.json")==freeze["rsi_sha256"]
    ledger={};chronology=[];physical=0
    for path in sorted((ROOT/"runs").glob("*/campaign.sqlite")):
        label=path.parent.name
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
            assert db.execute("pragma quick_check").fetchone()[0]=="ok"
            rows=db.execute("select eid,status,result,started,ended from trials order by id").fetchall()
        assert [r[0] for r in rows]==read(path.parent/"roster.json")["ids"]
        if not all(r[1]=="scored" for r in rows):raise ValueError("Incomplete trials "+label)
        ledger[label]={}
        for e,_st,s,begin,end in rows:
            result=json.loads(s);o=result["official"]
            assert o["split"]=="dev"
            assert o["macro_turns"]<=(25 if o["task_key"]=="long_t0" else 15)
            ledger[label][e]={"standard":o["success_1_0x"],"extended":o["success_1_5x"],
                             "steps":o["steps_taken"],"macros":o["macro_turns"],"begin":begin,"end":end}
            chronology.append([begin,end,label,e])
            physical+=1
    rounds=[]
    last={t:{e:training[t]["sources"][e] for e in training[t]["ids"]} for t in TASKS}
    gate={t:{e:"gate-"+t for e in plan["split"][t]["gate"]} for t in TASKS}
    seed=read(BASE);working=seed.copy()
    model_audit=[]
    for p in sorted((ROOT/"results").glob("rsi-??-*.json")):
        r=read(p);task=r["task"];name=p.stem;d=ROOT/"model"/name
        prm=read(d/"prompt.json");txt=(d/"prompt.txt").read_text()
        assert prm["markdown"]==txt and "dev_" not in txt
        assert all(f"T{i+1} |" in txt for i in range(4))
        if r["round"] in (2,4):
            assert "## Previous change on this task" in txt
        case_ids=training[task]["ids"]
        for img in prm["attachment_index"]:
            origin=img["origins"][0];i=int(origin["slot"][1:])-1;e=case_ids[i]
            folder=ROOT/"runs"/last[task][e]
            trial=read_rows(folder,[e])[e][0]
            frame=read(trial/"feedback-frames/action/frame.json")
            cam=origin["camera"];x=frame["images"][cam]
            content=(trial/"feedback-frames/action"/x["file"]).read_bytes()
            upright_content,_rgb,_size=upright(content,x["sha256"])
            assert frame["step"]==origin["step"] and frame["event"].get("call_id")==origin["call_id"]
            assert sha256(upright_content).hexdigest()==img["sha256"]==digest(d/"images"/img["file"])
        if r["simulation_count"]:
            paired={**r["training"],**r["gate"]}
            prior={**last[task],**gate[task]}
            assert set(paired)==set(prior)==set(ledger[name])
            for e,pair in paired.items():
                for f in ("standard","extended","steps","macros"):
                    assert pair["before"][f]==ledger[prior[e]][e][f] and pair["after"][f]==ledger[name][e][f]
            loss=any(v["before"][k] and not v["after"][k] for v in paired.values() for k in ("standard","extended"))
            gain=any(not v["before"]["standard"] and v["after"]["standard"] for v in paired.values())
            assert r["promoted"]==bool(gain and not loss and r["runtime_clean"])
            if r["promoted"]:
                work=read(d/"bindings.json")
                assert all(working[k]==work[k] for k in working if k!=task)
                working=work
                last[task]={e:name for e in last[task]};gate[task]={e:name for e in gate[task]}
        rounds.append({"round":r["round"],"task":task,"decision":r["decision"],"promoted":r["promoted"],
                "prediction":r.get("prediction",r.get("history",{}).get("prediction")),
                "error":r.get("error"),"training":r["training"],"gate":r["gate"],"simulation_count":r["simulation_count"],
                "native_gains":r.get("native_gains",[]),"native_losses":r.get("native_losses",[]),
                "prompt_length":len(txt),"image_count":len(prm["attachment_index"])})
    assert working==read(ROOT/"model/retained-modules.json")
    for path in sorted((ROOT/"model").rglob("dispatched.json")):
        d=path.parent
        sent,done,req=read(path),read(d/"completion.json"),read(d/"request.json")
        assert sent["wire_sha256"]==done["wire_sha256"]==req["wire_sha256"]
        assert done["advertised_family"]["family"]=="DeepSeek-V4.1-Flash"
        model_audit.append({"label":str(d.relative_to(ROOT/"model")),"tokens":done["usage"]["total_tokens"],
                    "images":len(req["images"]),"text_chars":req["input_text_chars"],"finish":done["finish_reason"],
                    "model":done["advertised_family"]["family"],"wire_sha256":done["wire_sha256"]})
    out=read(ROOT/"results/holdout.json");replay=read(ROOT/"results/replay.json")
    for t in TASKS:
        assert set(out[t])==set(plan["split"][t]["holdout"])
        for e,v in out[t].items():
            nm="holdout-rsi-"+t if t in freeze["changed"] else "holdout-agent-"+t
            for k in ("standard","extended","steps","macros"):
                assert v["agent"][k]==ledger["holdout-agent-"+t][e][k] and v["rsi"][k]==ledger[nm][e][k]
        assert all(e not in plan["historical_exposure"] and e not in plan["old_panel_excluded"] for e in out[t])
    assert set(rounds[i]["round"] for i in range(len(rounds)))<=set(range(1,5))
    start=min(c[0] for c in chronology);end=max(c[1] for c in chronology)
    summary={"split":"dev only","cohorts":plan["split"],"training":training,"rounds":rounds,"freeze":freeze,
          "holdout":out,"replay":replay,"holdout_counts":{t:pair_totals(out[t]) for t in TASKS},
          "replay_counts":{t:pair_totals(replay[t]) for t in TASKS},"model_audit":model_audit,"simulations":physical,
          "sim_counts_by_panel":{k:len(v) for k,v in ledger.items()},"registered_count":sum(len(spec["holdout"]) for spec in plan["split"].values()),
          "begin":start,"end":end,"window_seconds":(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds(),
          "tool_audit":{"read_package_specific_named":"Frozen candidate-specific inspection rejects named product before moving; the verified boolean is authoritative.",
          "active_named_product":"look_closer(query,exclude=(),side='auto'/'left'/'right') supports real view changes on a free hand; candidate visibility and registration still matter.",
          "middle_handle":"A boolean, not XYZ. Read center_xyz and front_normal_xy from a valid RGB-D fit; propose_grasps(kind='handle') returns measured contact, rotation and outward_xy."}}
    evidence={name:action_evidence(ROOT/"runs"/name,list(rows)) for name,rows in ledger.items()}
    write(ROOT/"results/action-evidence.json",evidence)
    summary["compiler_diagnostic"]=read(ROOT/"results/diagnostic-r03-goal.json")
    summary["formal_simulations"]=physical-len(summary["compiler_diagnostic"]["cases"])
    windows={}
    for stage,prefixes in {"baseline":("screen-","reserve-","gate-"),"revision":("rsi-",),
                           "holdout":("holdout-",),"historical_replay":("replay-",),
                           "separate_diagnostic":("diagnostic-",)}.items():
        trials=[(b,e) for b,e,n,_ in chronology if n.startswith(prefixes)]
        if trials:
            begin=min(b for b,e in trials);end=max(e for b,e in trials)
            windows[stage]={"trials":len(trials),"first_start":begin,"last_end":end,
                            "window_seconds":(datetime.fromisoformat(end)-datetime.fromisoformat(begin)).total_seconds()}
    summary["stage_windows"]=windows
    if (ROOT/"results/readback.json").is_file():summary["last_model_feedback"]=read(ROOT/"results/readback.json")
    write(ROOT/"results/summary.json",summary)
    print("Verified",physical,"simulated trials",[(t,pair_totals(out[t])["standard"]) for t in TASKS],"calls",len(model_audit),flush=True)
    import seal
    seal.ROOT=ROOT
    receipt=seal.archive("V8.1-RSI-wrong-answers",sorted(ledger))
    write(ROOT/"archive/receipt.json",receipt)
    print("Protected archive",receipt["sha256"],receipt["verified_members"],flush=True)

if __name__=="__main__":
    main()
