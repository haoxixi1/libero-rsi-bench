"""Evaluator-owned random streams. Policy code never receives the start identifier."""
import hashlib
import json

MASTER_SEED = 50232026


def grasp_seed(episode, role, index):
    raw = json.dumps([MASTER_SEED, str(episode), str(role), int(index)], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**63)
