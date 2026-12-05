"""Replay all 10 public historical inputs against the production serializer, without using an API key."""
import argparse
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import re

from archive_public import Archive, RELEASE, digest, public_sources, upright
from brief_v6 import prepare,choose_frames
from cloud_v6 import wire,rgb_wire_hash
from contract_v6 import compact,FIELDS
from prompt_v6 import seed,manual_text,arguments_text
from replay_v6 import V5,CACHE,read,write,json_file,static_checks
from signals_v6 import upgrade


def check_example(text, is_seed):
    sample=json.loads(text.rsplit("\nExample JSON output:\n",1)[1])
    forbidden={"required","optional","limits","max_source_bytes","type"}
    assert not set(sample)&forbidden
    if is_seed:
        assert {"modules"}<=set(sample)<={"modules","diagnosis","shared_helper"}
        assert set(sample["modules"])=={"goal","long","object","spatial"}
    else:
        required=set(FIELDS["required"])
        assert required<=set(sample)<=required|{"diagnosis","reflection","helper"}
        assert sample["expected_stage"] in {"S1","S2","S3","S4","S5"}
        assert all(set(item)=={"old","new"} for item in sample["edits"])


def main(out):
    ar=Archive(V5/"archives");meta,groups=public_sources(ar);props=CACHE/"proposals"
    data=ar.contents({f["path"] for g in groups.values() for r in g for f in r["frames"]})
    @lru_cache(maxsize=80)
    def load(path,sha):
        return upright(data[path],sha)
    fixed=seed(read(props/"seed/prompt.json"));st,sp=wire(fixed,{},[])
    check_example(st,True)
    write(out/"seed/prompt.txt",st);json_file(out/"seed/prompt.json",fixed)
    common=manual_text(fixed["skills"])
    all_results=[]
    for m in meta:
        n=m["n"];label=f"round-{n:02d}";d=out/label;original=read(props/label/"prompt.json")
        def compute(past,registered):
            body,images,raw=prepare(n,original,past,registered,props,lambda f:load(f["path"],f["sha"]))
            upgrade(body,n,past,registered,props)
            text,payload=wire(body,images,raw)
            return body,text,digest(compact(payload).encode()),images,raw
        body,text,wire_sha,images,raw=compute(meta,groups)
        check_example(text,False)
        past=meta[:n-1]+[{k:m[k] for k in ("n","task","parent_phase")}]
        safe={k:g for k,g in groups.items() if k[0]==m["task"] and (k[1]=="baseline" or int(k[1][1:3])<n)}
        body2,plain2,sha2,imgs2,raw2=compute(past,safe)
        assert plain2==text and sha2==wire_sha and raw==raw2 and images==imgs2 and body2==body
        assert common in st and common in text and body["skills"]==fixed["skills"]
        assert arguments_text() in st and arguments_text() in text
        assert all(c["frames"] for c in body["case_timelines"]) and 1<=len(images)<=6
        assert len({a["rgb_sha256"] for a in raw})==len(images)
        assert body["sources"]["parent_source"] in text and body["sources"]["bound_helper_source"] in text
        assert not re.search(r"\b(?:dev_\d+|r\d{2}v|test_id|test_ood)\b",text,re.I)
        counts=body["coverage"];assert counts["starts"]==8 and len(body["public_starts"])==8
        write(d/"prompt.txt",text);json_file(d/"prompt.json",body)
        for k,bits in images.items():
            write(d/k,bits)
        json_file(d/"image-origins.json",raw)
        if n in (6,8,9,10):
            names={"spatial":"黑碗","object":"单罐","goal":"抽屉","long":"双罐"}
            title=names[m["task"]]+f"第 {n} 轮输入"
            page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:17px/1.6 system-ui;color:#19283b}img{width:185px;max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f7;padding:1em}figure{display:inline-block;margin:6px;vertical-align:top}figcaption{font-size:.85em}</style>',
                  '<title>'+title+'</title><h1>'+title+'</h1><p>离线回放已记录的公开历史。共 8 个公开起点。<a href="prompt.txt">查看实际发送格式的完整正文</a></p><h2>八局中各个动作实际走到多少局</h2><pre>'+escape(json.dumps(counts,ensure_ascii=False,indent=2))+'</pre>']
            for case in body["case_timelines"]:
                page.append('<h2>'+escape(case["slot"]+' / '+case["policy"])+'</h2>')
                for frame in case["frames"]:
                    file=frame["file"];page.append(f'<figure><img src="{file}" alt="{file}"><figcaption>{frame["camera"]} · 曝光 {frame["step"]} 步<br>参照事件 {frame["event_step"]} 步</figcaption></figure>')
                page.append('<pre>'+escape('\n'.join(compact(e) for e in case["key_events"]))+'</pre>')
            write(d/"index.html","".join(page)+'</html>')
        all_results.append({"round":n,"task":m["task"],"chars":len(text),"wire_sha256":wire_sha,"images":len(images),
                            "rgb_wire_sha256":rgb_wire_hash(wire(body,images,raw)[1],raw),
                            "common_manual_sha":digest(common.encode()),"no_future_rebuild":True})
    # A physically stationary camera may offer a single unique exposure for both cases.
    def same(f):
        return b"fixture", "same-pixels",(4,4)
    rows=[("parent",{"slot":p,"phase":"baseline","official":False,"censored":[],"frames":[
        {"step":0,"camera":cam,"tag":"after","path":p+cam,"sha":"fixture"} for cam in ("agentview","wrist")]}) for p in ("P01","P02")]
    cases=[{"key_events":[],"frames":[]} for _ in rows]
    tiny,inv=choose_frames(rows,cases,same)
    assert len(tiny)==1 and all(c["frames"] for c in cases)
    static=static_checks(ar,props);json_file(out/"parser-checks.json",static)
    summary={"result":"PASS","physical_substrate":RELEASE,"public_replay":all_results,"seed_chars":len(st),
             "seed_sha":digest(compact(sp).encode()),"smallest_unique_capture":len(tiny),"literal_schema_examples_checked":11,
             "paid_calls":0,"new_resets":0}
    json_file(out/"offline-checks.json",summary);print(compact(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("out",type=Path);main(parser.parse_args().out)
