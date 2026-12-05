"""Rebuild the public-only V6 preview locally. No key, network, GPU, simulator or inference."""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from archive_public import Archive, RELEASE, digest, public_sources, upright
from brief_v6 import prepare
from cloud_v6 import wire
from contract_v6 import MAX_TOKENS, SKILLS_V6, SYSTEM, compact, seed_brief
from parser_v6 import candidate

COURSE=Path(__file__).resolve().parents[2]
V5=COURSE/"reports/agent-rsi/2026-12-03-v5"
CACHE=COURSE/"course_cache/agent-rsi/20261203-deepseek-io"
OUTPUT=COURSE/"reports/agent-rsi/2026-12-03-v6-preview"

def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    bits=text.encode("utf8") if isinstance(text,str) else text
    if not path.is_file() or path.read_bytes()!=bits:
        path.write_bytes(bits)

def json_file(path,value):
    write(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def read(path):
    return json.loads(path.read_bytes())

def static_checks(archive, props):
    prefix="releases/"+RELEASE[:12]+"/"
    names=["policy_review_v2.py","rsi_store_v2.py","evolution_v3.py","runtime_v5.py"]
    manifest_name=prefix+"manifest.json"
    root=prefix+"layout/tools/agent_rsi_v2/"
    files=archive.contents([manifest_name,*[root+x for x in names]])
    if digest(files[manifest_name])!=RELEASE:
        raise ValueError("Wrong frozen review module set")
    expected=json.loads(files[manifest_name])
    with TemporaryDirectory() as tmp:
        for name in names:
            if digest(files[root+name])!=expected[name]:
                raise ValueError("Changed frozen parser")
            (Path(tmp)/name).write_bytes(files[root+name])
        sys.path.insert(0,tmp)
        try:
            import runtime_v5, policy_review_v2, evolution_v3
            # Same three static registrations as runtime_v5.install(), without loading any robotics dependency.
            policy_review_v2.METHODS.update(runtime_v5.SIGNATURES)
            policy_review_v2.SKILL_METHODS.update(runtime_v5.SIGNATURES)
            assert len(policy_review_v2.SKILL_METHODS)==17
            r02=props/"round-02";old=read(r02/"prompt.json")
            text=read(r02/"completion.json")["text"];raw=json.loads(text)
            parent={"task":old["parent_source"],"helper":old["bound_helper_source"]}
            bad_code=deepcopy(raw);bad_code["edits"][0]["new"]=bad_code["edits"][0]["new"].replace("skills.pick(","skills.unregistered_tool(")
            if bad_code==raw:
                bad_code["edits"][0]["new"]+="\n    skills.unregistered_tool()"
            clean={k:v for k,v in raw.items() if k!="type"}
            tests={"original_R02":raw,"unknown_key":{**raw,"unregistered":True},"wrong_type":{**raw,"type":"text"},
                   "wrong_parent":{**raw,"parent_sha256":"0"*64},"undocumented_tool":bad_code,
                   "legacy_known_envelope":{"type":"json_object","reply":clean},
                   "wrong_envelope_type":{"type":"text","reply":clean},"without_echo":clean}
            out={}
            for k,p in tests.items():
                try:
                    _,diff,note=candidate(parent, text if k=="original_R02" else compact(p), "spatial",{},evolution_v3.candidate)
                    out[k]=dict(accepted=True,diff_chars=len(diff),diff_sha256=digest(diff.encode()),
                                stripped_json_mode_echo=note["stripped_json_mode_echo"])
                except ValueError as error:
                    out[k]=dict(accepted=False,reason=str(error))
            if {k for k,v in out.items() if v["accepted"]}!={"original_R02","without_echo","legacy_known_envelope"}:
                raise AssertionError(out)
            if out["original_R02"]["diff_sha256"]!="37e8a240f045a235f417b59c51c9c0db8bc4ad7dd4b2bbe3026753e6be99e131":
                raise AssertionError("R02 change differs from the frozen real-runtime replay")
            return {"release":RELEASE,"sources":{k:expected[k] for k in names},"raw_response_sha256":digest(text.encode()),"checks":out}
        finally:
            sys.path.remove(tmp)
            for name in ("runtime_v5","policy_review_v2","rsi_store_v2","evolution_v3"):
                sys.modules.pop(name,None)

def block_sizes(body,assignment):
    parts={}
    for group,keys in assignment.items():
        fields={k:body[k] for k in keys if k in body}
        if fields:
            parts[group]=len(compact(fields))-2
    total=len(compact(body))
    if sum(parts.values())>total:
        raise AssertionError("Double-counted text sections")
    parts["rest_including_JSON_delimiters"]=total-sum(parts.values())
    return {k:{"characters":n,"share_percent":round(100*n/total,1)} for k,n in parts.items()}

def old_blocks(old):
    # Flatten the feedback wrapper for accounting only. Report any punctuation difference in the remainder.
    b=dict(old)
    for key in ("probes","cases","previous_public_proposals","failure_diagnostics","attachments"):
        b[key]=b["feedback"][key]
    parts={}
    groups={"skills":["skills"],"public_starts":["probes"],"case_timelines":["cases"],
            "prior_public_attempts":["previous_public_proposals","previous_public_execution"],
            "rules_schema":["rules","limits","policy_contract","reply","stage_definition"],
            "sources":["parent_source","bound_helper_source","offered_sources"],"diagnostics_and_image_metadata":["failure_diagnostics","attachments"]}
    denom=len(compact(old))
    for key,fields in groups.items():
        parts[key]=sum(len(compact({f:b[f]}))-2 for f in fields if f in b)
    parts["rest_including_JSON_delimiters"]=denom-sum(parts.values())
    return {k:dict(characters=v,share_percent=round(100*v/denom,1)) for k,v in parts.items()}

def build(out=OUTPUT):
    props=CACHE/"proposals"
    archive=Archive(V5/"archives")
    meta,groups=public_sources(archive)
    # Only allowlist hashes after SQLite roster checks, verify each source member again against its simulator receipt.
    allow={f["path"] for group in groups.values() for r in group for f in r["frames"]}
    frame_raw=archive.contents(allow)
    @lru_cache(maxsize=160)
    def load_frame(path,sha):
        return upright(frame_raw[path],sha)
    seed=seed_brief(read(props/"seed/prompt.json"));seed_text,seed_wire=wire(seed,{},[])
    write(out/"seed/prompt.json",seed_text)
    json_file(out/"seed/packet-audit.json",{"mode":"offline_unsent","wire_sha256":digest(compact(seed_wire).encode()),
                                            "manual_sha256":digest(compact(seed["skills"]).encode()),"chars":len(seed_text)})
    metrics=[]
    for m in meta:
        n=m["n"];label=f"round-{n:02d}";path=out/label;frozen=props/label
        old=read(frozen/"prompt.json")
        brief,images,inventory=prepare(n,old,meta,groups,props,lambda f:load_frame(f["path"],f["sha"]))
        text,req=wire(brief,images,inventory)
        if not all(c["policy"]=="parent" or int(c["policy"][1:3])<n for c in brief["case_timelines"]):
            raise ValueError("Case with future evidence")
        if any(r["round"]>=n for r in brief["prior_public_attempts"]):
            raise ValueError("History with future evidence")
        if re.search(r"\b(?:dev_\d+|test_id|test_ood|r\d{2}v|validation)\b",text,re.I):
            raise ValueError("Episode identity or blind marker in model input")
        if any(x["sha256"] in text or x["rgb_sha256"] in text for x in inventory):
            raise ValueError("Image hash leaked into the model prompt")
        if len({a["rgb_sha256"] for a in inventory})!=len(images):
            raise ValueError("Duplicate model-facing pixels")
        if seed["skills"]!=brief["skills"] or compact(seed["skills"])!=compact(brief["skills"]):
            raise ValueError("Asymmetric robot manual")
        if any(p["stages"]!=r["stages"] for p,r in zip(brief["public_starts"],groups[m["task"],m["parent_phase"]])):
            raise ValueError("Stage changed in condensation")
        wire_id=digest(compact(req).encode());old_request=read(frozen/"request.json")
        if len(compact(old))!=old_request["input_text_chars"]:
            raise ValueError("Not the original V5 plain text")
        write(path/"prompt.json",text)
        for name,bits in images.items():
            write(path/name,bits)
        json_file(path/"packet-audit.json",{"mode":"offline_unsent","round":n,"parent_phase":m["parent_phase"],
                  "as_of":"before this round proposal","source_wire_sha256":old_request["wire_sha256"],
                  "wire_sha256":wire_id,"images":inventory,"public_trace_sha256":{r["slot"]:r["trace_hash"] for r in groups[m["task"],m["parent_phase"]]},
                  "system":SYSTEM,"image_labels":[x["text"] for x in req["messages"][1]["content"][1:] if x["type"]=="text"],
                  "max_tokens":MAX_TOKENS,"reasoning_effort":"high"})
        parts={"skills":["skills"],"public_starts":["public_starts"],"case_timelines":["case_timelines"],
               "prior_public_attempts":["prior_public_attempts"],"rules_schema":["allowed_python","response_schema","rules","action_budget","stage_definition"],
               "sources":["sources"]}
        body_parts=req["messages"][-1]["content"]
        placements=[p["place"] for p in brief["public_starts"] if "place" in p]
        oldimages=old_request["images"]
        metrics.append(dict(round=n,task=m["task"],v5_chars=old_request["input_text_chars"],v6_chars=len(text),
              v6_chars_system_and_labels=len(SYSTEM)+sum(len(q["text"]) for q in body_parts if q["type"]=="text"),
              v6_body_utf8_bytes=len(text.encode()),v5_blocks=old_blocks(old),v6_blocks=block_sizes(brief,parts),
              v5_images=len(oldimages),v5_unique_png=len({i["sha256"] for i in oldimages}),v6_images=len(images),
              v6_unique_png=len({i["sha256"] for i in inventory}),second_case_v5_images=len(old["feedback"]["cases"][1]["pictures"]),
              second_case_v6_images=len(brief["case_timelines"][1]["frames"]),zero_parent_site_counts=sum(p["single_sites"]==0 for p in placements),
              unknown_parent_site_counts=sum(p["single_sites"] is None for p in placements),source_role_checks=True,public_roster_rows=8,
              previous_rounds=[h["round"] for h in brief["prior_public_attempts"]],blind_marker_scan="passed",seed_manual_byte_equal=True))
    json_file(out/"v6_parser_checks.json",static_checks(archive,props))
    json_file(out/"v5_vs_v6_brief_metrics.json",{"measurement":"Unicode characters of model-facing primary JSON. System and image labels reported separately. No API token counts available for an unsent request.",
              "mode":"offline_unsent","new_simulation_resets":0,"paid_calls":0,"release":RELEASE,
              "shared_manual_value_chars":len(compact(SKILLS_V6)),"shared_manual_sha256":digest(compact(SKILLS_V6).encode()),
              "seed_chars":len(seed_text),"rounds":metrics})
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUTPUT)
    print([(x["round"],x["v6_chars"],x["v6_images"]) for x in build(p.parse_args().out)])
