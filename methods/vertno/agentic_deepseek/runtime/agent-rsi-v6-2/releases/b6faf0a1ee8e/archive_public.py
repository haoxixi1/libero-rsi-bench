"""Read only pre-registered public trials from the content-addressed V5 archive."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import tarfile
from tempfile import TemporaryDirectory

from PIL import Image

STUDY = "runs/formal-v5/"
RELEASE = "8b9c6b3e766483b1eafa7fa898bcfc7365ed1ff59e53d095fe0b3afbc80bf753"
ARCHIVE_SHA = "5434bbda61aa6d04e42629f88c896b7c48829cde757787d9ab8d495891ba1501"
def digest(data):
    return sha256(data).hexdigest()

class Archive:
    def __init__(self, archive_dir):
        receipt = json.loads((archive_dir / "AIR5023-v5-final-afe82a1707d9.json").read_bytes())
        self.path = archive_dir / receipt["name"]
        self.members = receipt["members"]
        if receipt["sha256"] != ARCHIVE_SHA:
            raise ValueError("Wrong frozen V5 archive")
        with self.path.open("rb") as f:
            if digest_file(f) != ARCHIVE_SHA:
                raise ValueError("Archive digest mismatch")

    def contents(self, names):
        # Hardlinks can precede their public aliases. Only materialize blobs whose digest was allowlisted.
        hashes = {self.members[name] for name in names}
        found = {}
        if hashes:
            with tarfile.open(self.path, "r|gz") as tar:
                for member in tar:
                    sha = self.members[member.name]
                    if member.isreg() and sha in hashes:
                        raw = tar.extractfile(member).read()
                        if digest(raw) != sha:
                            raise ValueError("Changed archive member: " + member.name)
                        found[sha] = raw
                        hashes.remove(sha)
                        if not hashes:
                            break
        if hashes:
            raise ValueError("Missing allowlisted content")
        return {name: found[self.members[name]] for name in names}

def digest_file(fp):
    h = sha256()
    for chunk in iter(lambda: fp.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()

def json_field(db, field):
    result = db.execute("SELECT json_extract(data, ?) FROM state WHERE id=1", ("$." + field,)).fetchone()[0]
    return json.loads(result) if isinstance(result, str) and result[:1] in ("[", "{") else result

def guard_phase(phase):
    if phase != "baseline" and not re.fullmatch(r"r\d\dp", phase):
        raise ValueError("Only public practice phases are permitted")

def details(db, task, phase, roster, study_prefix=STUDY):
    guard_phase(phase)
    if len(set(roster)) != 8 or len(roster) != 8:
        raise ValueError("Unexpected public roster")
    group = []
    for i, eid in enumerate(roster):
        rows = db.execute("SELECT id,result FROM trials WHERE phase=? AND task=? AND eid=? AND status='scored'",
                          (phase, task, eid)).fetchall()
        if len(rows) != 1:
            raise ValueError("Missing or ambiguous public source")
        trial, result = rows[0][0], json.loads(rows[0][1])
        official = result["official"]
        if official["episode_id"] != eid or official["split"] != "dev":
            raise ValueError("Public source identity mismatch")
        root = study_prefix + f"trials/{trial}/"
        frames = []
        for tag, f in result["frames"].items():
            if tag not in ("before","after","first_failed_tool","reading","last_reading","prior_clue"):
                raise ValueError("Unrecognized public capture label")
            for camera in ("agentview", "wrist"):
                rel = f["views"][camera]
                if study_prefix + rel != root + f"{tag}/{camera}.png":
                    raise ValueError("Frame path outside public source")
                frames.append(dict(path=study_prefix+rel, step=f["step"], camera=camera, tag=tag,
                                   sha=f["artifact_sha256"][camera+".png"]))
        group.append(dict(slot=f"P{i+1:02d}", official=official["success_1_5x"],
                          standard=official["success_1_0x"], macros=official["macro_turns"],
                          first=result["process"].get("first_failure"), stages=result["process"]["prefix_by_target"],
                          censored=result.get("terminal_censoring") or [],
                          frames=frames, root=root, phase=phase, task=task))
    return group

def public_sources(archive):
    name = STUDY + "campaign.sqlite"
    with TemporaryDirectory() as tmp:
        dbpath = Path(tmp)/"frozen.db"
        dbpath.write_bytes(archive.contents([name])[name])
        with closing(sqlite3.connect(dbpath.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            meta, groups = [], {}
            for i in range(10):
                field = f"rounds[{i}]."
                task = json_field(db, field+"task")
                parent_phase = json_field(db, field+"parent.p")
                kind = json_field(db, field+"kind")
                if task not in ("spatial","object","goal","long"):
                    raise ValueError("Unrecognized public task")
                if parent_phase != "baseline" and int(parent_phase[1:3]) >= i+1:
                    raise ValueError("A future parent was selected")
                row = dict(n=i+1,task=task,kind=kind,parent_phase=parent_phase,
                           promoted=bool(json_field(db, field+"against_champion.promoted")))
                if kind == "rejected":
                    row["reason"] = json_field(db, field+"reason")
                roster = json_field(db, "plan.probe."+task)
                for phase in ([parent_phase, f"r{i+1:02d}p"] if kind=="evaluated" else [parent_phase]):
                    if (task,phase) not in groups:
                        groups[task,phase] = details(db, task, phase, roster)
                meta.append(row)
    names = [r["root"] + f for rows in groups.values() for r in rows
             for f in ("measurements.jsonl","commands.json")]
    raw = archive.contents(names)
    for rows in groups.values():
        for r in rows:
            prefix = r["root"]
            r["events"] = [json.loads(line) for line in raw[prefix+"measurements.jsonl"].splitlines() if line]
            r["command_hash"] = digest(raw[prefix+"commands.json"])
            r["trace_hash"] = digest(raw[prefix+"measurements.jsonl"])
            if len(json.loads(raw[prefix+"commands.json"])) != r["macros"]:
                raise ValueError("Public macro count differs from actual commands")
    return meta, groups

def upright(raw, expected):
    if digest(raw)!=expected:
        raise ValueError("Frame differs from simulator-time receipt")
    with Image.open(BytesIO(raw)) as im:
        if im.mode!="RGB" or im.format!="PNG":
            raise ValueError("Expected original RGB PNG")
        fixed=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        out=BytesIO()
        fixed.save(out,format="PNG",optimize=False)
        return out.getvalue(), digest(fixed.tobytes()), fixed.size
