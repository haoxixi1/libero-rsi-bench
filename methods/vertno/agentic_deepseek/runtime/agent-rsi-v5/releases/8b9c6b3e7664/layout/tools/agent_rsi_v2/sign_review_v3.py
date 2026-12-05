"""Local review relay. Input is the original completed message read from the bound T3 thread."""
import argparse
import base64
import json
from pathlib import Path
import re
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding,rsa
from evolution_v3 import canonical,sha
from rsi_store_v2 import immutable


def create(private_file,public_file):
    if not private_file.exists():
        key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
        private_file.parent.mkdir(parents=True,exist_ok=True)
        with private_file.open("xb") as stream:
            stream.write(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        private_file.chmod(0o600)
    key=serialization.load_pem_private_key(private_file.read_bytes(),None)
    immutable(public_file,key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo))


def sign(private_file,study_marker,n,audit_bytes,msg,out):
    text=msg["text"]
    digest=sha(audit_bytes)
    if (msg["sourceThreadId"]!=study_marker["gemini_thread"] or msg["createdBy"]!="agent" or msg["status"]!="completed"
        or not msg.get("runId") or not msg.get("itemId") or digest not in text or not text.lstrip().startswith("[Gemini to ChatGPT]")):
        raise ValueError("No completed bound reviewer response for this exact audit")
    choices=re.findall(r"(?im)^decision\s*[=:]\s*(continue|stop|fix_in_new_version)\s*$",text)
    if len(choices)!=1:raise ValueError("One explicit reviewer decision required")
    provider={k:msg[k] for k in ("itemId","runId","createdBy","status","text")}
    body={"campaign":study_marker["nonce"],"round":n,"audit_sha256":digest,"decision":choices[0],
          "gemini":dict(provider,threadId=msg["sourceThreadId"])}
    key=serialization.load_pem_private_key(private_file.read_bytes(),None)
    public=key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    if sha(public)!=study_marker["reviewer_key_sha"]:raise ValueError("Reviewer key not registered for study")
    sig=key.sign(canonical(body).encode(),padding.PKCS1v15(),hashes.SHA256())
    immutable(out,canonical({"attestation":body,"signature_b64":base64.b64encode(sig).decode()}).encode())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("private",type=Path)
    modes=p.add_subparsers(dest="action",required=True)
    modes.add_parser("init").add_argument("public",type=Path)
    run=modes.add_parser("sign");run.add_argument("number",type=int)
    for key in ("marker","audit","message","out"):run.add_argument(key,type=Path)
    a=p.parse_args()
    if a.action=="init":create(a.private,a.public)
    else:sign(a.private,json.loads(a.marker.read_bytes()),a.number,a.audit.read_bytes(),json.loads(a.message.read_bytes()),a.out)
