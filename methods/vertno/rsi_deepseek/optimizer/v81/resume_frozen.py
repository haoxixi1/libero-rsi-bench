"""Complete the idempotent, already frozen evaluation independently of the optional readback's JSON formatting."""
import importlib.util
import json
from pathlib import Path
import fcntl
from study import ROOT,BASE,PLAN,verify_base,digest,read,write

def close_json(text):
    stack=[];inside=False;escaped=False
    for char in text:
        if inside:
            if escaped:escaped=False
            elif char==chr(92):escaped=True
            elif char=='"':inside=False
        elif char=='"':inside=True
        elif char in ("{","["):stack.append("}" if char=="{" else "]")
        elif char in ("}","]"):
            if not stack or stack.pop()!=char:return None
    if inside:return None
    tail="".join(reversed(stack))
    try:return json.loads(text+tail),tail
    except ValueError:return None

def recover_readback():
    p=ROOT/"model/outcome-readback/completion.json"
    done=read(p)
    text=done["text"];recovered=close_json(text)
    data={"feedback_only":True,"updated_policy":False,"original_completion_sha256":digest(p),"provider_finish":done["finish_reason"],
          "received_characters":len(text),"original_kept_verbatim":"model/outcome-readback/raw-response.txt"}
    if recovered:
        data["response"],data["appended_delimiters_for_analysis"]=recovered
        data["raw_parse_valid"]=not bool(data["appended_delimiters_for_analysis"])
    else:data["raw_parse_valid"]=False;data["response_text"]=text
    write(ROOT/"results/readback.json",data)

if __name__=="__main__":
    with (ROOT/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_base();freeze=read(ROOT/"results/final-freeze.json")
        assert freeze["agent_sha256"]==digest(BASE) and freeze["plan_sha256"]==digest(PLAN)
        final=ROOT/"model/retained-modules.json";assert digest(final)==freeze["rsi_sha256"]
        original=read(ROOT/"results/initial-freeze.json")["writer_and_protocol"]
        assert all(digest(ROOT/"src"/p)==h for p,h in original.items())
        recover_readback()
        spec=importlib.util.spec_from_file_location("registered_wrong_answer_campaign",ROOT/"src/campaign.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.evaluate_final(final)
        print("Completed registered evaluation without another proposal or feedback charge",flush=True)
