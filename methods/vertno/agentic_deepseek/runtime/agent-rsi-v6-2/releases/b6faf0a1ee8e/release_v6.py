"""Verify a new self-contained prompt overlay and the unchanged robot release it uses."""
import hashlib
import json
from pathlib import Path
import sys

BASE="8b9c6b3e766483b1eafa7fa898bcfc7365ed1ff59e53d095fe0b3afbc80bf753"
HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize(branch,tag):
    if sha(HERE/"manifest.json")!=tag:
        raise ValueError("V6 manifest hash changed")
    for name,expected in json.loads((HERE/"manifest.json").read_bytes()).items():
        if Path(name).name!=name or sha(HERE/name)!=expected:
            raise ValueError("Changed V6 source: "+name)
    v5=branch.parent/"agent-rsi-v5"
    release=v5/"releases"/BASE[:12]
    if sha(release/"manifest.json")!=BASE:
        raise ValueError("Wrong robot substrate")
    sys.path.insert(0,str(release/"layout/tools/agent_rsi_v2"))
    from engineering_v5 import init
    return init(v5,BASE)
