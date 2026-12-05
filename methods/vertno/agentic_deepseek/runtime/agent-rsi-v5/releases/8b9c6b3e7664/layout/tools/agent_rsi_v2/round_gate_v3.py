"""Block dispatches and robot resets until the bound Gemini review is attested."""
import base64
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from evolution_v3 import canonical, sha

DECISIONS=("continue","stop","fix_in_new_version")


def verify_review(study,state,round_number):
    study=Path(study)
    record=state["rounds"][round_number-1]
    if record["number"]!=round_number:raise ValueError("Round sequence changed")
    base=study/"reviews"/f"round-{round_number:02d}"
    brief=(base/"audit.json").read_bytes()
    packet=json.loads((base/"signed.json").read_bytes())
    body=packet["attestation"]
    provider=body["gemini"]
    public=(study/"locks/reviewer-public.pem").read_bytes()
    if sha(public)!=state["reviewer_key_sha"]:raise ValueError("Reviewer key changed")
    if (sha(brief)!=record["audit_sha256"] or body.get("audit_sha256")!=sha(brief)
            or body.get("round")!=round_number or body.get("campaign")!=state["campaign_nonce"]
            or provider.get("threadId")!=state["gemini_thread"] or provider.get("createdBy")!="agent"
            or provider.get("status")!="completed" or not provider.get("runId") or not provider.get("itemId")
            or body.get("decision") not in DECISIONS or sha(brief) not in provider.get("text","")
            or not re.search(r"(?im)^decision\s*[=:]\s*"+re.escape(body["decision"])+r"\s*$",provider["text"])):
        raise ValueError("Reviewer evidence does not match the completed round")
    with TemporaryDirectory() as tmp:
        sig=Path(tmp)/"signature";sig.write_bytes(base64.b64decode(packet["signature_b64"],validate=True))
        check=subprocess.run(["openssl","dgst","-sha256","-verify",str(study/"locks/reviewer-public.pem"),
                              "-signature",str(sig)],input=canonical(body).encode(),capture_output=True)
    if check.returncode!=0:raise ValueError("Invalid reviewer attestation signature")
    return body["decision"]


def next_allowed(study,state):
    for n in range(1,len(state["rounds"])+1):
        if verify_review(study,state,n)!="continue":raise ValueError("Reviewer halted the campaign")
    if len(state["rounds"])>=10:raise ValueError("Ten-round limit reached")


def reset_allowed(study,state,phase):
    if state.get("schema")!="air5023-v3":return
    if phase in ("smoke","baseline"):
        if state["rounds"] or state.get("active") or state.get("frozen"):
            raise ValueError("The fixed baseline cannot be tuned or restarted during evolution")
        return
    if phase=="final":
        if not state.get("frozen") or state.get("active"):raise ValueError("Final policy must be frozen")
        for n in range(1,len(state["rounds"])+1):
            verify_review(study,state,n)
        return
    match=re.fullmatch(r"r(\d\d)[pv]",phase)
    if not match:raise ValueError("Unregistered V3 simulation phase")
    next_allowed(study,state)
    n=int(match[1])
    if n!=len(state["rounds"])+1 or (state.get("active") or {}).get("number")!=n:
        raise ValueError("No accepted V3 candidate for this round")
