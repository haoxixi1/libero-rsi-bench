"""Export small evidence and model transcripts; private keys and raw depth stay outside."""
from hashlib import sha256
from pathlib import Path
import io
import json
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilot_v7 import PUBLIC
import bootstrap_v7 as boot

def main(tag):
    if not tag.replace("-","").isalnum():raise ValueError("Invalid export name")
    base=boot.V7
    archive=base/"results"/(tag+".tar.gz")
    wanted=list((base/"results").glob("*.json"))+list((base/"runs").glob("frozen*.json"))+list((base/"src").glob("*.py"))
    wanted+=list((base/"model").glob("*.json"))
    names=("prompt.json","prompt.txt","request.json","catalog.json","completion.json","reasoning.txt","raw-response.txt","change.diff","bindings.json","transport-envelope.json","metadata-layout.json")
    for n in names:wanted+=list((base/"model").glob("*/"+n))
    files={p.relative_to(base).as_posix():p for p in wanted if p.is_file()}
    for f in (base/"runs").glob("*/roster.json"):files[f.relative_to(base).as_posix()]=f
    for f in (base/"runs").glob("*/capture-adjudication.json"):files[f.relative_to(base).as_posix()]=f
    for study in [base/"runs"/"agent-public"]:
        from audit_v7 import read_rows
        for group in PUBLIC.values():
            for eid,(folder,r,events) in read_rows(study,group,False).items():
                for name in ("measurements.jsonl","commands.json"):
                    p=folder/name
                    if p.is_file():files["public-evidence/"+eid+"/"+name]=p
                for tag2 in ("event-carry_obstacle_witness","after"):
                    frame=r.get("frames",{}).get(tag2)
                    if not frame:continue
                    for cam,rel in frame.get("views",{}).items():
                        p=study/rel;raw=p.read_bytes()
                        if sha256(raw).hexdigest()!=frame["artifact_sha256"][cam+".png"]:raise ValueError("Changed camera frame")
                        files[f"public-evidence/{eid}/{tag2}-step{frame['step']}-{cam}.png"]=p
    if archive.exists():raise FileExistsError(archive)
    prepared={}
    boot.setup()
    from round_v7 import brief
    for directory in sorted((base/"model").glob("round-*")):
        if not (directory/"prompt.json").is_file():continue
        packet=json.loads((directory/"prompt.json").read_bytes())
        task=packet["task"]["key"];n=int(directory.name.split("-")[-1])
        study=base/"runs/agent-public"
        for i in range(1,n):
            prior=json.loads((base/"results"/f"round-{i:02}.json").read_bytes())
            if prior["task"]==task and prior["promoted"]:study=base/"runs"/f"r{i:02}-{task}"
        _,images,index=brief(study,task)
        if index!=packet["attachment_index"]:raise ValueError("Image inventory changed")
        for item in index:
            data=images[item["file"]]
            if sha256(data).hexdigest()!=item["sha256"]:raise ValueError("Sent camera data differs")
            prepared[f"model/{directory.name}/images/{item['file']}"]=data
    with tarfile.open(archive,"x:gz",compresslevel=3) as out:
        manifest={}
        for name,p in sorted(files.items()):
            raw=p.read_bytes();manifest[name]=sha256(raw).hexdigest()
            info=tarfile.TarInfo(name);info.size=len(raw);out.addfile(info,io.BytesIO(raw))
        for name,raw in sorted(prepared.items()):
            manifest[name]=sha256(raw).hexdigest()
            info=tarfile.TarInfo(name);info.size=len(raw);out.addfile(info,io.BytesIO(raw))
        raw=json.dumps(manifest,sort_keys=True).encode()
        info=tarfile.TarInfo("contents-sha256.json");info.size=len(raw);out.addfile(info,io.BytesIO(raw))
    print(json.dumps({"name":archive.name,"bytes":archive.stat().st_size,"sha256":sha256(archive.read_bytes()).hexdigest(),"members":len(files)+len(prepared)}))
if __name__=="__main__":main(sys.argv[1])
