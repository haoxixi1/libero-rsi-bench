"""One production serializer for offline previews and the later explicitly started campaign."""
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from contract_v6 import MAX_TOKENS, SYSTEM, compact

def hashed(data):
    return sha256(data.encode() if isinstance(data,str) else data).hexdigest()

def wire(body, images, inventory):
    if body.get("format") == "v6-structured":
        from prompt_v6 import render
        text=render(body)
    else:
        text=compact(body)
    parts=[{"type":"text","text":text}]
    if list(images) != [a["file"] for a in inventory]:
        raise ValueError("Attachment order differs between audit and wire")
    for a in inventory:
        name=a["file"];raw=images[name]
        if hashed(raw)!=a["sha256"]:
            raise ValueError("Changed frame on wire")
        descriptions=[f"{o['policy']} {o['slot']} step {o['step']} {o['camera']}" for o in a["origins"]]
        label=f"{name}: {' / '.join(descriptions)}; upright RGB, {a['width']} x {a['height']}."
        parts.extend([{"type":"text","text":label},{"type":"image_url","image_url":{
            "detail":"original","url":"data:image/png;base64,"+base64.b64encode(raw).decode("ascii")}}])
    payload={"model":"deepseek-flash","messages":[{"role":"system","content":SYSTEM},{"role":"user","content":parts}],
             "stream":False,"thinking":{"type":"enabled"},"reasoning_effort":"high","max_tokens":MAX_TOKENS,
             "response_format":{"type":"json_object"}}
    return text,payload

def write_once(path,bits):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()==bits:
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(bits); f.flush(); os.fsync(f.fileno()); tmp=Path(f.name)
    try:
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=bits:
                raise ValueError("Immutable artifact changed: "+str(path))
    finally:
        tmp.unlink(missing_ok=True)

def rgb_wire_hash(payload, inventory):
    """Compare identical JSON text, settings, dimensions and RGB pixels across lossless PNG encoders."""
    from copy import deepcopy
    from io import BytesIO
    from PIL import Image
    copy=deepcopy(payload)
    frames=[p["image_url"] for p in copy["messages"][1]["content"] if p["type"]=="image_url"]
    if len(frames)!=len(inventory):
        raise ValueError("Attachment count differs")
    for part,record in zip(frames,inventory):
        prefix="data:image/png;base64,"
        if not part["url"].startswith(prefix):
            raise ValueError("Expected PNG data URL")
        bits=base64.b64decode(part["url"][len(prefix):],validate=True)
        with Image.open(BytesIO(bits)) as im:
            if im.format!="PNG" or im.mode!="RGB" or im.size!=(record["width"],record["height"]) or hashed(im.tobytes())!=record["rgb_sha256"]:
                raise ValueError("Mismatch between sent pixels and camera evidence")
        part["url"]={"rgb_sha256":record["rgb_sha256"],"size":[record["width"],record["height"]]}
    return hashed(compact(copy))

def complete(directory,body,images,inventory,provider,key,legacy):
    """The prepare-only replay never calls this function or loads a credential."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    text,payload=wire(body,images,inventory)
    data=compact(payload).encode()
    ident={"wire_sha256":hashed(data),"input_text_chars":len(text),
           "images":[{"file":i["file"],"sha256":i["sha256"]} for i in inventory]}
    if body.get("format") == "v6-structured":
        write_once(directory/"prompt.json",compact(body).encode())
        write_once(directory/"prompt.txt",text.encode())
    else:
        write_once(directory/"prompt.json",text.encode())
    write_once(directory/"request.json",compact(ident).encode())
    done=directory/"completion.json"
    if done.exists():
        record=json.loads(done.read_bytes())
        if record["wire_sha256"]!=ident["wire_sha256"]:
            raise ValueError("Changed proposal request")
        return record
    catalog,_=provider.provider_json(provider.MODELS_ENDPOINT,key,legacy)
    model=provider.catalog_identity(catalog,MAX_TOKENS)
    write_once(directory/"catalog.json",compact(model).encode())
    # O_EXCL is the actual charge reservation. Existing markers require reconciliation, never an automatic retry.
    with (directory/"dispatched.json").open("xb") as f:
        f.write(compact(ident).encode());f.flush();os.fsync(f.fileno())
    answer,httpid=provider.provider_json(provider.ENDPOINT,key,legacy,data)
    choices=answer.get("choices") or []
    if len(choices)!=1:
        raise ValueError("Unexpected number of provider choices")
    choice=choices[0];message=choice.get("message") or {}
    text_out=message.get("content")
    raw_text=text_out if isinstance(text_out,str) else ""
    write_once(directory/"raw-response.txt",raw_text.encode())
    if isinstance(message.get("reasoning_content"),str):
        write_once(directory/"reasoning.txt",message["reasoning_content"].encode())
    provider.check_completion_identity(model,answer.get("model"))
    usage=answer.get("usage") or {}
    if not answer.get("id") or not all(type(usage.get(k)) is int for k in ("prompt_tokens","completion_tokens","total_tokens")):
        raise ValueError("Incomplete provider usage record")
    record={"wire_sha256":ident["wire_sha256"],"completed":datetime.now(timezone.utc).isoformat(),"http_request_id":httpid,"id":answer["id"],"returned_model":answer["model"],
            "advertised_family":model,"usage":usage,"finish_reason":choice.get("finish_reason"),"text":raw_text}
    write_once(done,compact(record).encode())
    return record
