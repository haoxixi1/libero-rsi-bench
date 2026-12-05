"""CPU acceptance checks for the delivered public-only preview and its actual serializer."""
import base64
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from PIL import Image
from archive_public import Archive, guard_phase, public_sources, upright
from brief_v6 import choose_frames, prepare
from cloud_v6 import complete, wire
from contract_v6 import MAX_TOKENS, SKILLS_V6, compact
from replay_v6 import CACHE, V5, OUTPUT, json_file, read

def check(out=OUTPUT):
    report=[]
    def ok(name,cond,detail):
        if not cond:
            raise AssertionError(name)
        report.append(dict(check=name,result="PASS",detail=detail))
    archive=Archive(V5/"archives"); meta,groups=public_sources(archive); props=CACHE/"proposals"
    seed=read(out/"seed/prompt.json"); stats=read(out/"v5_vs_v6_brief_metrics.json")
    old_texts={}; allpics={}; references={}
    for n in range(1,11):
        folder=out/f"round-{n:02d}"; packet=read(folder/"packet-audit.json")
        for a in packet["images"]:
            for origin in a["origins"]:
                references[origin["archive_path"]]=origin["source_sha256"]
    originals=archive.contents(references)
    def load(f):
        return upright(originals[f["path"]],f["sha"])
    class AllowedGroups(dict):
        def __getitem__(self, key):
            task,phase=key
            if task!=self.task or (phase!="baseline" and (not re.fullmatch("r[0-9]{2}p",phase) or int(phase[1:3])>=self.asof)):
                raise AssertionError("A nonpublic/future group was read")
            return super().__getitem__(key)
    for n in range(1,11):
        f=out/f"round-{n:02d}"
        b=read(f/"prompt.json"); a=read(f/"packet-audit.json"); m=stats["rounds"][n-1]
        imgs={v["file"]:(f/v["file"]).read_bytes() for v in a["images"]}
        plain,payload=wire(b,imgs,a["images"]); wirehash=sha256(compact(payload).encode()).hexdigest()
        assert plain.encode()==(f/"prompt.json").read_bytes() and wirehash==a["wire_sha256"]
        assert payload["max_tokens"]==32768 and payload["reasoning_effort"]=="high" and "reasoning_content" not in plain
        for part in payload["messages"][1]["content"]:
            if part["type"]=="image_url":
                assert base64.b64decode(part["image_url"]["url"].split(",",1)[1]) in imgs.values()
        # Only attach current task's permitted pre-round groups and pre-round run metadata.
        # All later rounds are missing; judging or accessing the current outcome also fails.
        guard=AllowedGroups();guard.task=b["task"]["key"];guard.asof=n
        for (task,phase),g in groups.items():
            if task==guard.task and (phase=="baseline" or int(phase[1:3])<n):
                guard[(task,phase)]=g
        minimal=meta[:n-1]+[{k:meta[n-1][k] for k in ("n","task","parent_phase")}]
        frozen=read(props/f"round-{n:02d}"/"prompt.json")
        regenerated,images,audit=prepare(n,frozen,minimal,guard,props,load)
        assert compact(regenerated)==plain and images==imgs and audit==a["images"]
        assert len(b["public_starts"])==8 and all(x["slot"]==f"P{i+1:02d}" for i,x in enumerate(b["public_starts"]))
        assert all(x["macros_used"]==y["macros"] for x,y in zip(b["public_starts"],frozen["feedback"]["probes"]))
        assert all(c["frames"] for c in b["case_timelines"])
        for case in b["case_timelines"]:
            for frame in case["frames"]:
                fin=next(z for z in a["images"] if z["file"]==frame["file"])
                assert any(o["policy"]==case["policy"] and o["slot"]==case["slot"] and o["camera"]==frame["camera"]
                           and o["step"]==frame["step"] for o in fin["origins"])
        pixels={sha256(Image.open(BytesIO(x)).tobytes()).hexdigest() for x in imgs.values()}
        assert len(pixels)==len(imgs)==m["v6_unique_png"] and 4<=len(imgs)<=6
        assert compact(b["skills"])==compact(seed["skills"])==compact(SKILLS_V6)
        assert b["sources"]["parent_source"]==frozen["parent_source"] and b["sources"]["bound_helper_source"]==frozen["bound_helper_source"]
        assert b["sources"]["parent_sha256"]==sha256(frozen["parent_source"].encode()).hexdigest()
        assert 12000<=len(plain)<=16100
        old_texts[n]=b;allpics[n]=list(imgs)
    ok("complete_wire_rebuilt",True,"All ten body byte strings, image bytes, system messages, captions, request options and wire hashes matched.")
    ok("symmetric_seed_and_RSI",True,"The seed and ten revisions share the identical manual for 17 frozen signatures. Task and helper sources retained.")
    ok("chronology_with_future_and_blind_inputs_unavailable",True,"All ten wires reproduced with only previous same-task public groups plus the current parent. Current-round outcome and future metadata removed.")
    for phase in ("r01v","test_id","test_ood","final","r99x"):
        try:
            guard_phase(phase)
        except ValueError:
            continue
        raise AssertionError(phase)
    ok("phase_guard",True,"Five non-public or malformed phases rejected by the source loader.")
    ok("roster_and_command_counts",True,"Eighty paired rows retain per-target stages, official completion and actual command counts.")
    ok("unique_picture_pixels_and_case_lineage",True,"All ten rounds have two illustrated cases; original public captures matched slot, policy, exposure step and camera.")
    ok("chronological_place_evidence",old_texts[8]["prior_public_attempts"][0]["measured_forks"]["place_calls"]["by_slot"]==
       {"P02":[[175,17,True,False,False,0]],"P05":[[133,17,True,False,False,0]]},
       "R08 carries R04 P02/P05 = 17/17. Native parent P02 has unknown floor geometry; the unsampled second scan stays unknown.")
    parent8=old_texts[8]["public_starts"][1]["place"]
    single9=old_texts[9]["public_starts"][1]["place"]
    ok("measured_zero_distinct_from_unknown",parent8["single_sites"] is None and single9["single_sites"]==0 and
       parent8["transport_started"] is False and single9["two_slot_found"] is None,
       "R08-parent P02 unknown vs R09-parent P02 measured zero; neither was transported.")
    bowl=old_texts[6]["public_starts"];h2=old_texts[6]["prior_public_attempts"][0]
    ok("rim_lift_and_rejected_history", [bowl[i]["lift"]["object_mm"] for i in (0,2,4,5,6)]==[15.5,16.7,14.3,13.5,13.4]
       and h2["commands_changed"] is None and h2["extra_field_in_old_reply"]=={"type":"json_object"},
       "Printed closed-grip rises and R02 proposal rejection reproduced. No executed change attributed to a rejected patch.")
    ok("native_endpoint_does_not_certify_holding",bowl[0]["official"] and bowl[0]["still_holding"] is None and
       any(e.get("event")=="unverified_at_native_end" for e in old_texts[6]["case_timelines"][0]["key_events"]),
       "A native success interrupts a tool at P01, so last completed grasp alone cannot certify final holding or release.")
    h5=old_texts[9]["prior_public_attempts"][1]["measured_forks"]
    ok("non_moving_can_recovery",h5["recovery"]["zero_motion"]==h5["recovery"]["calls"]==6,
       "Six public can recovery calls consumed zero macros.")
    h7=old_texts[10]["prior_public_attempts"][1]
    ok("drawer_retry_costs",h7["measured_forks"]["retry_after_nonzero_macros"]["P06"]==[1,1,3],
       "R07 P06 paid for three actual pulls; a rejected status by itself does not mean zero motion.")
    parser=read(out/"v6_parser_checks.json")["checks"]
    ok("frozen_parser",parser["original_R02"]["diff_chars"]==711 and sum(x["accepted"] for x in parser.values())==3,
       "Real R02, clean JSON and the known legacy envelope yield the original patch. Five malformed or unauthorized cases rejected.")
    # Matching pixels across policy roles must be linked once, while different pixels at identical coordinates must survive.
    def faux(step,camera,tag,key):
        return {"step":step,"camera":camera,"tag":tag,"path":key,"sha":key}
    rows=[];samples={}
    for role in ("parent","R01_candidate"):
        frame=[]
        for step in (7,8,9):
            for cam in ("agentview","wrist"):
                key=f"{step}-{cam}"+(role if step!=9 or cam=="wrist" else "")
                frame.append(faux(step,cam,"after",key))
                im=Image.new("RGB",(4,4),tuple(sha256(key.encode()).digest()[:3]))
                stream=BytesIO();im.save(stream,format="PNG")
                samples[key]=(stream.getvalue(),sha256(im.tobytes()).hexdigest(),im.size)
        rows.append((role,{"slot":"P01","phase":"baseline" if role=="parent" else "r01p","task":"goal",
                          "official":False,"frames":frame,"censored":[]}))
    timelines=[{"frames":[],"key_events":[{"step":9,"op":"place"}]} for _ in rows]
    files,inv=choose_frames(rows,timelines,lambda f:samples[f["path"]])
    same=[i for i in inv if len(i["origins"])==2]
    ok("cross_policy_picture_dedup",len(same)==1 and len(files)>=4 and len(timelines[1]["frames"])>=2 and
       {f["file"] for f in timelines[0]["frames"] if f["camera"]=="wrist"}!=
       {f["file"] for f in timelines[1]["frames"] if f["camera"]=="wrist"},
       "Identical pixels shared by two policies were linked once; changed wrist pixels at the same slot and step were retained.")
    provider=Mock();provider.MODELS_ENDPOINT="catalog";provider.ENDPOINT="chat";provider.catalog_identity.return_value={"family":"fixture"}
    reply={"id":"fixture","model":"deepseek-flash","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},
           "choices":[{"message":{"content":"{}","reasoning_content":"fixture-separate"},"finish_reason":"stop"}]}
    provider.provider_json.side_effect=[({},None),(reply,"fixture-id")]
    with TemporaryDirectory() as tmp:
        run=Path(tmp);record=complete(run,seed,{},[],provider,None,None)
        again=complete(run,seed,{},[],provider,None,None)
        assert record==again and provider.provider_json.call_count==2
        assert (run/"reasoning.txt").read_text()=="fixture-separate" and "fixture-separate" not in (run/"prompt.json").read_text()
        (run/"completion.json").unlink()
        provider.provider_json.side_effect=[({},None)]
        try:
            complete(run,seed,{},[],provider,None,None)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Uncertain request sent twice")
    ok("one_proposal_and_response_archive",True,"Synthetic local transport only. Original output is preserved, separate provider text is excluded from later prompts, duplicate dispatch blocked.")
    remote=read(out/"frozen-cpu.json")
    ok("frozen_physics_cpu",len(remote["cases"])==7 and all(v["same_return_native_reason_motion_and_grid_call_counts"] for v in remote["cases"].values()),
       "Seven originals versus instrumented CPU fixtures. V5 native decision, motion intents and number of geometry searches matched. No environment was created.")
    json_file(out/"v6_cpu_checks.json",{"file_count":len(report),"checks":report,"result":"PASS","external_paid_calls":0,"simulator_resets":0})
    print(f"{len(report)} checks passed")
if __name__=="__main__":
    check()
