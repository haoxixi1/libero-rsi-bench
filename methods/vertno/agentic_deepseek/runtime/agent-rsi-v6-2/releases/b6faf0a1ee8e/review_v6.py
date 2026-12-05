"""Check the V6 wire and then perform the established physical and provider audit on the immutable snapshot."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from cloud_v6 import hashed, wire
from contract_v6 import compact
from release_v6 import initialize


def verify_wire(snapshot,label):
    folder=snapshot/"proposals"/label
    evidence=snapshot/"feedback"/label
    body=json.loads((folder/"prompt.json").read_bytes())
    inventory=json.loads((evidence/"image-origins.json").read_bytes())
    images={item["file"]:(evidence/item["file"]).read_bytes() for item in inventory}
    text,request=wire(body,images,inventory)
    receipt=json.loads((folder/"request.json").read_bytes())
    if text.encode()!=(folder/"prompt.txt").read_bytes() or hashed(compact(request))!=receipt["wire_sha256"]:
        raise ValueError("Cannot reconstruct the exact V6 wire")
    seed_folder=snapshot/"proposals/seed"
    seed=json.loads((seed_folder/"prompt.json").read_bytes())
    seed_text,seed_wire=wire(seed,{},[])
    if (seed_text.encode()!=(seed_folder/"prompt.txt").read_bytes() or
            hashed(compact(seed_wire))!=json.loads((seed_folder/"request.json").read_bytes())["wire_sha256"]):
        raise ValueError("Cannot reconstruct fixed Agent wire")
    task=dict(body["task"]);task.pop("key")
    return {"skills":body["skills"],"seed_task":task,"feedback":{"probes":body["public_starts"]},"rendered":text},receipt


def run(branch,tag,number):
    initialize(branch,tag)
    import snapshot_v5
    snapshot_v5.verify_wire=verify_wire
    return snapshot_v5.analyze(branch/"runs/formal-v6",number)


if __name__=="__main__":
    result=run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
    print(json.dumps({k:result[k] for k in ("round","decision","source_resets")}))
