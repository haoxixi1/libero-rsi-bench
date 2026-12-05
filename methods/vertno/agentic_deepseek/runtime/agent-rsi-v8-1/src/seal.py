"""Archive only completed project runs, independently verify every member, and copy to shared storage."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
from tempfile import NamedTemporaryFile

from run_v8 import ROOT


def digest(path):
    with path.open("rb") as stream:
        h=sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def verify(path, hashes):
    with tarfile.open(path,"r:gz") as packed:
        members={m.name:m for m in packed if m.isfile()}
        if set(members)!=set(hashes)|{"manifest-sha256.json"}:raise ValueError("Archive member mismatch")
        embedded=json.load(packed.extractfile(members["manifest-sha256.json"]))
        if embedded!=hashes:raise ValueError("Archive manifest mismatch")
        for name,expected in hashes.items():
            if sha256(packed.extractfile(members[name]).read()).hexdigest()!=expected:
                raise ValueError("Archive digest mismatch: "+name)


def archive(tag, studies):
    members={}
    for directory in ("src","model","revisions","results"):
        for path in (ROOT/directory).rglob("*"):
            if path.is_file() and path.suffix in (".py",".json",".txt",".diff",".png"):
                members[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/"logs").glob("*.log"):
        if path.is_file() and not path.is_symlink():
            members[path.relative_to(ROOT).as_posix()]=path
    for study in studies:
        folder=ROOT/"runs"/study
        roster=json.loads((folder/"roster.json").read_bytes())
        with sqlite3.connect((folder/"campaign.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as con:
            if con.execute("pragma quick_check").fetchone()[0]!="ok":raise ValueError("Damaged ledger "+study)
            done=con.execute("select eid,status from trials order by id").fetchall()
            if [x[0] for x in done]!=roster["ids"] or any(x[1]!="scored" for x in done):
                raise ValueError("Unfinished ledger "+study)
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix in (".json",".jsonl",".sqlite",".npz",".png",".py"):
                members[path.relative_to(ROOT).as_posix()]=path
    hashes={n:digest(p) for n,p in sorted(members.items())}
    local=ROOT/"archive"/("AIR5023-"+tag+".tar.gz")
    local.parent.mkdir(parents=True,exist_ok=True)
    if not local.exists():
        with NamedTemporaryFile(dir=local.parent,delete=False) as temp:tmp=Path(temp.name)
        try:
            with tarfile.open(tmp,"w:gz",compresslevel=3) as packed:
                for name,p in sorted(members.items()):
                    item=tarfile.TarInfo(name);item.size=p.stat().st_size
                    with p.open("rb") as f:packed.addfile(item,f)
                data=json.dumps(hashes,sort_keys=True).encode()
                item=tarfile.TarInfo("manifest-sha256.json");item.size=len(data);packed.addfile(item,io.BytesIO(data))
            verify(tmp,hashes)
            os.link(tmp,local)
        finally:tmp.unlink(missing_ok=True)
    else:verify(local,hashes)
    shared=Path("/root/autodl-fs/Course-Teacher/agent-rsi-v8-1")/local.name
    shared.parent.mkdir(parents=True,exist_ok=True)
    h=digest(local)
    if not shared.exists():
        with NamedTemporaryFile(dir=shared.parent,delete=False) as f:tmp=Path(f.name)
        try:
            shutil.copyfile(local,tmp)
            if digest(tmp)!=h:raise ValueError("Shared copy mismatch")
            os.replace(tmp,shared)
        finally:tmp.unlink(missing_ok=True)
    if digest(shared)!=h:raise ValueError("Existing shared copy differs")
    receipt={"file":local.name,"sha256":h,"bytes":local.stat().st_size,"verified_members":len(hashes),"shared":str(shared)}
    print(json.dumps(receipt))
    return receipt

if __name__=="__main__":
    import sys
    archive(sys.argv[1],sys.argv[2:])
