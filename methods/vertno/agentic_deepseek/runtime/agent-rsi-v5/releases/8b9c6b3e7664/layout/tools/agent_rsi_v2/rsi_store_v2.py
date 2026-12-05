"""Content-addressed task sources and transactional reset accounting for one V2 study."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

from policy_review_v2 import TASKS, checksum, review

MAX_RESETS=448
SHORT_TO_KEY={"spatial":"spatial_t0","object":"object_t0","goal":"goal_t0","long":"long_t0"}
PROBE_STARTS=(1,3,4,8,11,14,17,23)
SMOKE_STARTS=tuple(sorted(PROBE_STARTS)[:2])
VALIDATION_STARTS=tuple(i for i in range(24) if i not in PROBE_STARTS)
PROTOCOL="single-task-paired-8-plus-16-probe-smoke-v2"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+".tmp")
    with tmp.open("wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def immutable(path,data):
    if path.exists():
        if path.read_bytes()!=data:raise ValueError("Immutable artifact changed: "+str(path))
    else:atomic(path,data)


def preregister(dev):
    def ids(indices,task=None):
        starts=set(indices)
        return [ep["episode_id"] for ep in dev if ep["init_state_id"] in starts and (task is None or ep["task_key"]==SHORT_TO_KEY[task])]
    result={"design":PROTOCOL,"smoke":ids(SMOKE_STARTS),"baseline":ids(range(25)),"probe":{t:ids(PROBE_STARTS,t) for t in TASKS},
            "validation":{t:ids(VALIDATION_STARTS,t) for t in TASKS},
            "final":ids(range(25)),"max_rounds":10,"global_reset_limit":MAX_RESETS}
    if (len(result["smoke"]),len(set(result["baseline"])),len(set(result["final"])))!=(8,100,100):
        raise ValueError("Unexpected development split or initial state IDs")
    for task in TASKS:
        probe=set(result["probe"][task]);validation=set(result["validation"][task])
        if len(probe)!=8 or len(validation)!=16 or probe & validation:
            raise ValueError("Expected eight probes and sixteen other validation starts for "+task)
        smoke=set(ids(SMOKE_STARTS,task))
        if len(smoke)!=2 or not smoke < probe or smoke & validation:
            raise ValueError("Both diagnostic smoke starts must come from the public probes for "+task)
    return result


class Ledger:
    def __init__(self,study,readonly=False):
        self.dir=Path(study)
        database=self.dir/"campaign.sqlite"
        self.db=sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True,timeout=3.0) if readonly else sqlite3.connect(database,timeout=3.0)
        self.db.row_factory=sqlite3.Row
        if readonly:return
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS trials(id INTEGER PRIMARY KEY, phase TEXT NOT NULL, slot INTEGER NOT NULL,
            attempt INTEGER NOT NULL, eid TEXT NOT NULL, task TEXT NOT NULL, module TEXT NOT NULL, bundle TEXT NOT NULL,
            status TEXT NOT NULL, started TEXT NOT NULL, ended TEXT, result TEXT, error TEXT,
            UNIQUE(phase,slot,attempt));
          CREATE INDEX IF NOT EXISTS by_source ON trials (task,module,eid);
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    def get_state(self):
        row=self.db.execute("SELECT data FROM state WHERE id=1").fetchone()
        return json.loads(row[0]) if row else None

    def save_state(self,state):
        with self.db:
            self.db.execute("INSERT INTO state VALUES (1,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",(encode(state),))

    def reserve(self,phase,slot,ep,task,module,bundle,retry=False):
        # Explicit writer transaction prevents lost reservations even if an alternate entry point is used.
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row=self.db.execute("SELECT * FROM trials WHERE phase=? AND slot=? ORDER BY attempt DESC LIMIT 1",(phase,slot)).fetchone()
            if row and (row["eid"]!=ep["episode_id"] or row["bundle"]!=bundle):
                raise ValueError("Cannot change the assigned version or start in an existing phase")
            if row and (row["status"]=="scored" or not retry):
                self.db.commit();return None
            if self.count()>=MAX_RESETS:
                raise ValueError("448 reset reservations exhausted, including interrupted/failed attempts")
            cur=self.db.execute("INSERT INTO trials(phase,slot,attempt,eid,task,module,bundle,status,started) VALUES (?,?,?,?,?,?,?,'started',?)",
                                (phase,slot,1+row["attempt"] if row else 1,ep["episode_id"],task,module,bundle,now()))
            self.db.commit()
            return cur.lastrowid
        except BaseException:
            self.db.rollback();raise

    def finish(self,ident,data,error=None):
        with self.db:
            cur=self.db.execute("UPDATE trials SET status=?,ended=?,result=?,error=? WHERE id=? AND status='started'",
                                ("error" if error else "scored",now(),encode(data),error,ident))
            if cur.rowcount!=1:raise RuntimeError("Reservation was not in started state")

    def count(self):
        return self.db.execute("SELECT count(*) FROM trials").fetchone()[0]

    def scored_count(self,phase):
        return self.db.execute("SELECT count(DISTINCT slot) FROM trials WHERE phase=? AND status='scored'",(phase,)).fetchone()[0]

    def trials(self,phase):
        rows=self.db.execute("""SELECT t.* FROM trials t JOIN
            (SELECT slot,MAX(attempt) a FROM trials WHERE phase=? GROUP BY slot) s
            ON s.slot=t.slot AND s.a=t.attempt WHERE t.phase=? ORDER BY t.slot""",(phase,phase))
        return [unpack(r) for r in rows]

    def matched(self,phase,task,ids):
        # Retrieve only these starts. In particular, a baseline feedback packet never reads
        # the outcome JSON or image references of its sixteen validation neighbours.
        if not ids:return []
        marks=",".join("?" for _ in ids)
        rows=self.db.execute(f"""SELECT t.* FROM trials t JOIN
            (SELECT slot,MAX(attempt) a FROM trials WHERE phase=? AND task=? AND eid IN ({marks}) GROUP BY slot) s
            ON s.slot=t.slot AND s.a=t.attempt WHERE t.phase=? AND t.status='scored'""",(phase,task,*ids,phase))
        by={r["eid"]:unpack(r) for r in rows}
        return [by[e] for e in ids if e in by]


def unpack(r):
    d=dict(r)
    if d.get("result"):d["result"]=json.loads(d["result"])
    return d


def freeze_bundle(study,sources):
    if set(sources)!=set(TASKS):raise ValueError("Need exactly four named task modules")
    hashes={}
    for t in TASKS:
        data=review(sources[t]).encode()
        key=checksum(data)
        immutable(study/"modules"/(key+".py"),data)
        hashes[t]=key
    raw=encode(hashes).encode()
    key=checksum(raw)
    immutable(study/"bundles"/(key+".json"),raw)
    return key


def load_bundle(study,key):
    source=(study/"bundles"/(key+".json")).read_bytes()
    if checksum(source)!=key:raise ValueError("Bundle manifest hash mismatch")
    hashes=json.loads(source)
    if set(hashes)!=set(TASKS):raise ValueError("Invalid archived task bundle")
    modules={}
    for t,digest in hashes.items():
        raw=(study/"modules"/(digest+".py")).read_bytes()
        if checksum(raw)!=digest:raise ValueError("Task archive hash mismatch")
        modules[t]=review(raw)
    return hashes,modules


def compare_official_task(old,new,ids,task):
    def paired(rows):
        if (len(rows)!=16 or any(r["task"]!=task or r["status"]!="scored" for r in rows)
                or {r["eid"] for r in rows}!=set(ids) or len(set(ids))!=16):
            raise ValueError("Promotion requires 16 matching scored starts of the selected task")
        return {r["eid"]:bool(r["result"]["official"]["success_1_0x"]) for r in rows}
    before,after=paired(old),paired(new)
    gained=sum(after[e] and not before[e] for e in ids)
    lost=sum(before[e] and not after[e] for e in ids)
    return {"task":task,"before":sum(before.values()),"after":sum(after.values()),"delta":gained-lost,
            "gained_starts":gained,"lost_starts":lost,"standard_paired_starts":len(ids)}


def compare_process(old,new,probe_ids):
    def scored(items):
        return {r["eid"]:r["result"] for r in items if r["status"]=="scored" and r["eid"] in probe_ids}
    a,b=scored(old),scored(new)
    if len(probe_ids)!=8 or set(a)!=set(probe_ids) or set(b)!=set(probe_ids):
        return {"retained":False,"reason":"missing matched process evidence"}
    delta=[b[e]["process"]["progress_units"]-a[e]["process"]["progress_units"] for e in probe_ids]
    official=sum(int(b[e]["official"]["success_1_0x"])-int(a[e]["official"]["success_1_0x"]) for e in probe_ids)
    unsafe=any(b[e]["process"]["issues"] for e in probe_ids)
    return {"retained":not unsafe and (official>0 or (sum(delta)>0 and official==0)),"paired_progress_gain":sum(delta),
            "starts_advanced":sum(v>0 for v in delta),"starts_regressed":sum(v<0 for v in delta),
            "standard_success_delta":official,"unsafe_observation":unsafe}


def select_next_task(ledger,state,focus=None):
    """Choose from frozen, scored observations. Never compare the raw two-object and one-object scales."""
    plan,rounds=state["plan"],state["rounds"]
    if rounds and not rounds[-1].get("decision"):
        return {"task":rounds[-1]["task"],"reason":"resume_registered_round","scores":{}}
    if len(rounds)>=plan["max_rounds"]:
        return {"task":None,"reason":"iteration_limit","scores":{}}
    scores={}
    for task in TASKS:
        validation=ledger.matched(state["champion_phase_by_task"][task],task,plan["validation"][task])
        champ_probes=ledger.matched(state["champion_probe_by_task"][task],task,plan["probe"][task])
        probes=ledger.matched(state["pool"][task]["phase"],task,plan["probe"][task])
        if (len(validation),len(champ_probes),len(probes))!=(16,8,8):
            raise ValueError("Incomplete paired scores before selecting "+task)
        def successes(rows):
            return sum(bool(r["result"]["official"]["success_1_0x"]) for r in rows)
        vrate=successes(validation);champ_probe=successes(champ_probes)
        history=[r for r in rounds if r["task"]==task]
        cooled=(len(history)>=2 and history[-1]["number"]==rounds[-1]["number"]
                and not any(row["decision"].get("official",{}).get("promoted") or
                            row["decision"].get("exploration",{}).get("retained") for row in history[-2:]))
        scores[task]={"validation_successes":vrate,"pool_probe_successes":successes(probes),
                      "champion_probe_successes":champ_probe,"mastered":vrate==16 and champ_probe==8,
                      "mean_probe_fraction":sum(r["result"]["process"]["progress_units"] /
                                      r["result"]["process"]["max_units"] for r in probes)/8,
                      "rounds":len(history),"cooldown":cooled}
    eligible=[t for t in TASKS if not scores[t]["mastered"]]
    if not eligible:return {"task":None,"reason":"all_champions_24_of_24","scores":scores}
    if focus:
        order=focus[len(rounds)%len(focus):]+focus[:len(rounds)%len(focus)]
        task=next((t for t in order if t in eligible),None)
        return {"task":task,"reason":"explicit_focus_order","scores":scores}
    ready=[t for t in eligible if not scores[t]["cooldown"]] or eligible
    def priority(t):
        row=scores[t]
        return (row["validation_successes"],row["pool_probe_successes"],row["mean_probe_fraction"],row["rounds"],TASKS.index(t))
    return {"task":min(ready,key=priority),"reason":"lowest_official_success","scores":scores}

