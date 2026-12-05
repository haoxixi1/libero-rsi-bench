"""One chargeable model dispatch per proposal; uncertain delivery is never retried implicitly."""
import json
from pathlib import Path

from deepseek_v2 import MODELS_ENDPOINT,ENDPOINT,catalog_identity,check_completion_identity,provider_json
from feedback_v3 import wire
from evolution_v3 import canonical,sha
from rsi_store_v2 import immutable,now


def dispatch(directory,body,images,key,legacy,max_tokens=24576):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    prompt,payload=wire(body,images,max_tokens)
    raw=canonical(payload).encode()
    identity={"wire_sha256":sha(raw),"input_text_chars":len(prompt),
              "images":[{"file":name,"sha256":sha(data)} for name,data in images]}
    immutable(directory/"request.json",canonical(identity).encode())
    immutable(directory/"prompt.json",prompt.encode())
    completion=directory/"completion.json"
    if completion.is_file():
        record=json.loads(completion.read_bytes())
        if record["wire_sha256"]!=identity["wire_sha256"]:raise ValueError("Model request changed")
        return record
    if (directory/"dispatched.json").exists():raise ValueError("Uncertain prior dispatch. Reconcile provider receipt before sending again.")
    catalog,_=provider_json(MODELS_ENDPOINT,key,legacy)
    model=catalog_identity(catalog,max_tokens)
    immutable(directory/"catalog.json",canonical(model).encode())
    immutable(directory/"dispatched.json",canonical({"time":now(),**identity}).encode())
    answer,httpid=provider_json(ENDPOINT,key,legacy,raw)
    returned=answer.get("model");check_completion_identity(model,returned)
    choices=answer.get("choices") or []
    if len(choices)!=1:raise ValueError("Unexpected number of provider completions")
    ch=choices[0];text=(ch.get("message") or {}).get("content")
    usage=answer.get("usage") or {}
    if not answer.get("id") or not all(type(usage.get(k)) is int for k in ("prompt_tokens","completion_tokens","total_tokens")):
        raise ValueError("Incomplete provider usage record")
    record={"wire_sha256":identity["wire_sha256"],"completed":now(),"http_request_id":httpid,"id":answer["id"],
            "returned_model":returned,"advertised_family":model,"usage":usage,"finish_reason":ch.get("finish_reason"),
            "text":text if isinstance(text,str) else ""}
    immutable(completion,canonical(record).encode())
    return record
