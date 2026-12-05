"""Preregistered engineering qualification and separate eligibility for the four-task learning study."""
from hashlib import sha256

from active_preflight import digest, load, measured_checks, valid_digest
from preflight_lock import STARTS, canonical
from process_eval import TARGETS


def observed_rows(directory, summary):
    rows={}
    for eid,record in summary["cases"].items():
        path=directory/record["folder"]
        result=load(path/"result.json")
        native=result["official"]
        commands=load(path/"commands.json")
        rows[eid]={
            "native":{k:native.get(k) for k in ("episode_id","split","task_key","steps_taken",
                                                 "success_1_0x","success_1_5x","macro_turns")},
            "macro_steps":[c["step"] for c in commands],
            "prefix":result["process"]["prefix_by_target"],
            "issues":result["process"]["issues"],"provider_errors":result["process"]["provider_errors"],
            "error":result.get("error"),"terminal_censoring":result["terminal_censoring"],
            "supported_detachments":result["supported_detachments"],
            "result_sha256":digest(path/"result.json"),"commands_sha256":digest(path/"commands.json")
        }
    return rows


def decide(checks, rows):
    registered={eid:task for task,starts in STARTS.items() for eid in starts}
    if set(rows)!=set(registered):raise ValueError("The research freeze requires all eight registered episodes")
    anomalies=[];official=[];physical=[];lifts=[];moves=[];releases=[]
    for eid,task in registered.items():
        row=rows[eid];native=row["native"];steps=row["macro_steps"];prefix=row["prefix"]
        if (native["episode_id"]!=eid or native["split"]!="dev" or native["task_key"]!=task+"_t0"
                or any(type(native[k]) is not bool for k in ("success_1_0x","success_1_5x"))
                or (native["success_1_0x"] and not native["success_1_5x"])
                or type(native["steps_taken"]) is not int or not isinstance(steps,list)
                or type(native["macro_turns"]) is not int or not 0<=native["macro_turns"]<=(25 if task=="long" else 15)
                or len(steps)!=native["macro_turns"] or sorted(set(steps))!=steps
                or any(type(s) is not int or not 0<=s<native["steps_taken"] for s in steps)
                or set(prefix)!=set(TARGETS[task]) or any(type(n) is not int or not 0<=n<=5 for n in prefix.values())
                or not all(valid_digest(row.get(k)) for k in ("result_sha256","commands_sha256"))
                or row["error"] or row["issues"] or row["provider_errors"]):
            anomalies.append(eid)
        if native["success_1_0x"] or native["success_1_5x"]:official.append(eid)
        for obj,level in prefix.items():
            if level>=3:
                physical.append([eid,obj])
                if task!="goal":lifts.append([eid,obj])
            if level>=4:moves.append([eid,obj])
            if level>=5:releases.append([eid,obj])
        for proof in row["supported_detachments"]:
            releases.append([eid,proof["query"]])
    missing=[key for key,v in checks.items() if not v]
    strict=bool(not anomalies and not missing and official and lifts and moves and releases)
    # The only sensory limitation specifically permitted is incomplete double-package confirmation.
    eligible=bool(not anomalies and not set(missing)-{"long_core"} and official and physical)
    tier="A" if strict else "B" if eligible else "C"
    return {"tier":tier,"eligible":tier in ("A","B"),"strict_passed":strict,"missing_visual_checks":missing,
            "official_episodes":official,"physical_S3_or_later":physical,"lifted":lifts,
            "transported_or_pulled":moves,"supported_release":releases,"anomalies":anomalies,
            "strict_unmet":[label for label,passed in (("all_visual_roles",not missing),("official_task",official),
                ("lift",lifts),("transport_or_pull",moves),("supported_release",releases),("integrity",not anomalies)) if not passed]}


def assemble(combined,runtime,rows):
    checks=measured_checks(combined,runtime)
    for task,cases in combined["active"]["cases"].items():
        for case in cases:
            row=rows[case["episode_id"]]
            if (case["native"]!=row["native"] or case["macro_steps"]!=row["macro_steps"]
                    or case["native_result_sha256"]!=row["result_sha256"] or case["commands_sha256"]!=row["commands_sha256"]):
                raise ValueError("Engineering result does not match its archived active-vision evidence")
    return {"schema":"air5023-study-freeze-v1","strict_visual_preflight":combined,"engineering_rows":rows,
            "rows_sha256":sha256(canonical(rows)).hexdigest(),"decision":decide(checks,rows)}


def validate_study(report,runtime):
    expected=assemble(report["strict_visual_preflight"],runtime,report["engineering_rows"])
    if report!=expected or not expected["decision"]["eligible"]:
        raise ValueError("The frozen engineering study does not meet its preregistered eligibility tier")
