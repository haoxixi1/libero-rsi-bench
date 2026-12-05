"""Export official per-episode records, exact paired comparisons and a deduplicated cost ledger."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from runtime import ROOT, read, write, write_once
from harness.budget_tracker import CostLedger
from harness.stats_and_report import CLUSTERS_ORDER, exact_mcnemar_test, generate_comparison_report

RESULTS = ROOT/"results"


def raw_trials(dbpath):
    with closing(sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        for ident,eid,status,data in db.execute("select id,eid,status,result from trials order by id"):
            yield str(dbpath.parent/"trials"/str(ident)),eid,status,json.loads(data) if data else {}


def sum_cost(results):
    total = CostLedger()
    peak = 0
    for r in results:
        cost = dict(r.get("cost") or {})
        total.merge(CostLedger(**{k:val for k,val in cost.items() if k in CostLedger.__dataclass_fields__}))
        peak = max(peak,(r.get("gpu") or {}).get("peak_used_mib") or 0)
    return {**total.to_dict(),"peak_whole_card_mib":peak}


def metrics(rows):
    n=len(rows)
    k=sum(r["success_1_0x"] for r in rows)
    j=sum(r["success_1_5x"] for r in rows)
    return {"n":n,"sr_1_0x":k,"sr_1_5x":j,"sr_1_0x_rate":k/n,"sr_1_5x_rate":j/n}


def policy_summary(side,split,rows,store,lock):
    ns=[r["native"] for r in rows]
    m=metrics(ns)
    steps=sum(r["steps_taken"] for r in ns)
    clusters=Counter(r["failure_cluster"] for r in ns)
    by_task={key:metrics([r for r in ns if r["task_key"]==key]) for key in sorted({r["task_key"] for r in ns})}
    by_axis={key:metrics([r for r in ns if r["ood_axis"]==key]) for key in sorted({r["ood_axis"] for r in ns if r["ood_axis"]})}
    return {"policy_id":side,"family":"agentic","control_mode":"macro_target_eef","split":split,
        "env_backend":"libero","perception_mode":"rgbd_projection","noise_sigma_mm":10.0,"sealed_sha256":lock,
        "num_episodes":len(ns),"success_1_0x_count":m["sr_1_0x"],"success_1_5x_count":m["sr_1_5x"],
        "sr_1_0x":m["sr_1_0x_rate"],"sr_1_5x":m["sr_1_5x_rate"],
        "mean_steps":steps/len(ns),"mean_macro_turns":sum(r["macro_turns"] for r in ns)/len(ns),
        "per_task":by_task,"per_ood_axis":by_axis,"failure_clusters":{k:clusters[k] for k in CLUSTERS_ORDER},
        "cost_ledger":sum_cost([store[str(ROOT/r["folder"])] for r in rows])}


def main():
    final=read(RESULTS/"final-test.json")
    by_case={}
    lifecycle={}
    known_calls=set()
    for name in ("agent-rsi-v8","agent-rsi-v8-1","agent-rsi-v8-1-rsi","agent-rsi-v8-2",ROOT.name):
        p=ROOT.parent/name
        completed=[]
        attempts=Counter()
        for db in sorted(set((p/"runs").glob("*/campaign.sqlite")) | set((p/"withdrawn").glob("*/*/campaign.sqlite"))):
            for folder,eid,status,res in raw_trials(db):
                if p==ROOT and db.parent.name.startswith("test-"):
                    by_case[folder] = res
                    continue
                attempts[status]+=1
                if res:completed.append(res)
        usage=Counter()
        new_provider_calls=[]
        for path in sorted((p/"model").rglob("completion.json")):
            rec=read(path)
            identity=rec.get("id") or rec.get("http_request_id")
            if not identity or identity in known_calls or "usage" not in rec:
                continue
            known_calls.add(identity)
            u=rec["usage"]
            for k in ("prompt_tokens","completion_tokens","total_tokens"):
                usage[k]+=u.get(k,0)
            usage["reasoning_tokens_included_in_completion"]+=(u.get("completion_tokens_details") or {}).get("reasoning_tokens",0)
            new_provider_calls.append(str(path.relative_to(p)))
        lifecycle[name]={"development_attempt_status":dict(attempts),"recorded_simulation_cost":sum_cost(completed),
                         "unique_new_api_responses":new_provider_calls,"provider_tokens":dict(usage)}
    selected=defaultdict(list)
    used=set()
    for r in final["rounds"]:
        chunk=read(RESULTS/"rounds"/f"test-{r['number']:02d}-a{r['attempt']:02d}.json")
        for side in ("agent","rsi"):
            for row in chunk[side]:
                used.add(str(ROOT/row["folder"]))
                assert by_case[str(ROOT/row["folder"])]["official"]==row["native"]
                selected[(chunk["split"],side)].append(row)
    assert len(used)==final["physical_episodes"]
    summaries={}
    paired={}
    axis_drop={}
    paired_tasks={}
    double_can=[]
    for split in ("sealed_id","sealed_ood"):
        group=[]
        for side in ("agent","rsi"):
            rows=selected[split,side]
            dest=RESULTS/"official-format"/split/side
            group.append(dest)
            summary=policy_summary(side,split,rows,by_case,final["official_sealed_sha256"])
            write(dest/"summary.json",summary)
            write_once(dest/"episodes.jsonl",("\n".join(json.dumps(r["native"],ensure_ascii=False,separators=(",",":")) for r in rows)+"\n").encode())
            summaries[(split,side)]=summary
        generate_comparison_report(group,RESULTS/"official-format"/split/"comparison")
        b=selected[split,"agent"];a=selected[split,"rsi"]
        assert [r["native"]["episode_id"] for r in b]==[r["native"]["episode_id"] for r in a]
        for horizon in ("success_1_0x","success_1_5x"):
            gains=sum(y["native"][horizon] and not x["native"][horizon] for x,y in zip(b,a))
            losses=sum(x["native"][horizon] and not y["native"][horizon] for x,y in zip(b,a))
            paired[split+"_"+horizon]={"new":gains,"lost":losses,"exact_two_sided_p":exact_mcnemar_test(gains,losses)}
        groups=defaultdict(list)
        for x,y in zip(b,a):
            one,two=x["native"],y["native"]
            groups[one["task_key"],one["ood_axis"] or "id"].append((one,two))
            if one["task_key"]=="long_t0":
                double_can.append({"split":split,"episode_id":one["episode_id"],"axis":one["ood_axis"] or "id",
                      "agent":one,"rsi":two,"agent_evidence":x["folder"],"rsi_evidence":y["folder"]})
        paired_tasks[split]={}
        for (task,axis),pairs in groups.items():
            bucket={}
            for key in ("success_1_0x","success_1_5x"):
                wins=sum(y[key] and not x[key] for x,y in pairs)
                losses=sum(x[key] and not y[key] for x,y in pairs)
                bucket[key]={"n":len(pairs),"agent":sum(x[key] for x,y in pairs),"rsi":sum(y[key] for x,y in pairs),
                             "rsi_only":wins,"agent_only":losses,"exact_p":exact_mcnemar_test(wins,losses)}
            paired_tasks[split].setdefault(task,{})[axis]=bucket
    for side in ("agent","rsi"):
        reference=summaries["sealed_id",side]
        byaxis=summaries["sealed_ood",side]["per_ood_axis"]
        axis_drop[side]={ax:{"n":fig["n"],"standard_change_percentage_points":100*(fig["sr_1_0x_rate"]-reference["sr_1_0x"]),
                              "extended_change_percentage_points":100*(fig["sr_1_5x_rate"]-reference["sr_1_5x"])}
                         for ax,fig in byaxis.items()}
    physical=sum_cost([by_case[p] for p in used])
    excluded=[r for p,r in by_case.items() if p not in used and r]
    write(RESULTS/"experiment-ledger.json",{"accepted_sealed_unique_physical":len(used),"accepted_sealed_cost":physical,
          "withdrawn_sealed_recorded_attempts":len(set(by_case)-used),"withdrawn_sealed_cost":sum_cost(excluded),
          "development_lineage_v8_to_final":lifecycle,"recorded_completed_provider_requests":len(known_calls),
          "accounting":"Per-side cost includes shared rollouts. Actual sealed totals count each physical episode once. "
                        "GPU hours are measured episode wall time on the reserved GPU, not billed server uptime. "
                        "Developer time, initial downloads and V1–V7 engineering are outside this V8 lineage."})
    write(RESULTS/"comparison-details.json",{"summaries":{k[0]+"/"+k[1]:v for k,v in summaries.items()},
          "paired":paired,"ood_change_from_same_policy_id":axis_drop})
    assert len(double_can)==53 and len({e["episode_id"] for e in double_can})==53
    write(RESULTS/"paired-tasks.json",paired_tasks)
    write(RESULTS/"double-can-pairs.json",double_can)
    task_names={"spatial_t0":"黑碗","object_t0":"单罐","goal_t0":"抽屉","long_t0":"双罐"}
    axis_names={"id":"常规","objects_layout":"布局","robot_init_state":"机械臂起点","language_instruction":"指令","camera_visual":"相机与画面"}
    appendix=["# 逐任务与双罐配对明细","","每个格子比较同一组起点。新完成指只有 RSI 达标，丢失指只有固定 Agent 达标。","",
              "| 条件 | 任务 | 起点数 | 标准 Agent / RSI | 标准新完成 / 丢失 | 加时 Agent / RSI | 加时新完成 / 丢失 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for split,tasks in paired_tasks.items():
        for task,axes in tasks.items():
            for axis,item in axes.items():
                std,ext=item["success_1_0x"],item["success_1_5x"]
                appendix.append(f"| {axis_names[axis]} | {task_names[task]} | {std['n']} | {std['agent']} / {std['rsi']} | {std['rsi_only']} / {std['agent_only']} | {ext['agent']} / {ext['rsi']} | {ext['rsi_only']} / {ext['agent_only']} |")
    appendix+=["","## 双罐的 53 个起点","","每格两个符号依次表示标准与加时是否成功。","",
               "| 起点 | 条件 | Agent 标准 / 加时 | RSI 标准 / 加时 | 物理步 Agent / RSI | 宏动作 Agent / RSI |",
               "|---|---|---:|---:|---:|---:|"]
    def mark(r):
        return " / ".join("✓" if r[k] else "×" for k in ("success_1_0x","success_1_5x"))
    for pair in double_can:
        x,y=pair["agent"],pair["rsi"]
        appendix.append(f"| {pair['episode_id']} | {axis_names[pair['axis']]} | {mark(x)} | {mark(y)} | {x['steps_taken']} / {y['steps_taken']} | {x['macro_turns']} / {y['macro_turns']} |")
    write_once(RESULTS/"逐任务与双罐配对明细.md",("\n".join(appendix)+"\n").encode())
    print("Official report writer ran on four complete per-policy/per-split directories.",flush=True)


if __name__=="__main__":
    main()
