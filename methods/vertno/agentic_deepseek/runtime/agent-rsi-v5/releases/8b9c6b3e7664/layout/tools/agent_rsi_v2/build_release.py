"""Build a content-addressed V5 overlay from hash-verified, sealed V3 and V4 sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_files(root, manifest, expected):
    if digest(manifest) != expected:
        raise ValueError("Unrecognized base manifest")
    pairs = json.loads(manifest.read_bytes())
    for name, sha in pairs.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != sha:
            raise ValueError("Base source changed: " + name)
        yield name, path


def build(branch, overlay):
    prior = branch.parent / "agent-rsi-v3"
    base = prior / "releases/53b4238ce251"
    pinned = dict(pinned_files(base / "layout/tools/agent_rsi_v2", base / "manifest.json",
                     "53b4238ce251e0fa865bfe2c8fb69365ec41c01f926da9823da13f27bda4acb4"))
    v4 = prior / "v4/code"
    pinned.update(pinned_files(v4, v4 / "manifest.json",
                  "59f25549665caa7a9863c299d28179da07116f5ddcee9b9307400de24e8f9093"))
    for path in sorted(overlay.glob("*.py")):
        if path.name in pinned:
            raise ValueError("Base modules cannot be overwritten")
        pinned[path.name] = path
    index = {n: digest(p) for n,p in sorted(pinned.items())}
    raw = (json.dumps(index, sort_keys=True, separators=(",",":")) + "\n").encode()
    tag = hashlib.sha256(raw).hexdigest()
    parent = branch / "releases"
    dest = parent / tag[:12]
    if dest.exists():
        if (dest / "manifest.json").read_bytes() != raw:
            raise ValueError("Digest prefix collision")
        if any(digest(dest / "layout/tools/agent_rsi_v2" / n) != h for n,h in index.items()):
            raise ValueError("An existing version is damaged")
        return tag
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        staged = Path(temp) / "release"
        code = staged / "layout/tools/agent_rsi_v2"
        code.mkdir(parents=True)
        for name,path in pinned.items():
            copy = code / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
            if digest(copy) != index[name]:
                raise ValueError("Copied file differs")
        (staged / "manifest.json").write_bytes(raw)
        shutil.copyfile(base / "runtime.json", staged / "runtime.json")
        # Mirror only read-only benchmark and archived test-fixture links from the sealed substrate.
        for name in ("course_resource","course_cache","tools/evidence","tools/agent_rsi"):
            source=base/"layout"/name
            if source.is_dir():
                (staged/"layout"/name).symlink_to(source.resolve(),target_is_directory=True)
        os.rename(staged, dest)
    return tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", type=Path)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    print(build(args.branch.resolve(), args.overlay.resolve()))
