"""Narrow normalization followed by the unmodified, content-addressed V5 candidate reviewer."""
import json

def candidate(parent, raw_text, task, offered, frozen_candidate):
    raw=json.loads(raw_text)
    if not isinstance(raw,dict):
        raise ValueError("Expected one JSON object")
    stripped=False
    if "type" in raw and raw["type"]!="json_object":
        raise ValueError("Unexpected response-format echo")
    if "reply" not in raw and "type" in raw:
        raw=dict(raw)
        del raw["type"]
        stripped=True
    new,diff,notes=frozen_candidate(parent,raw,task,offered)
    return new,diff,{**notes,"stripped_json_mode_echo":stripped}
