"""Create a self-contained offline review index and a per-episode contact sheet."""
import html
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw


def main(folder):
    rows = [json.loads(line) for line in (folder/"episodes.jsonl").read_text().splitlines() if line]
    blocks = []
    for row in rows:
        eid = row["episode_id"]
        phase_dir = folder/"review"/eid
        phase_dir.mkdir(parents=True, exist_ok=True)
        phases = [p for p in sorted(phase_dir.glob("*.png")) if p.name != "sheet.png"]
        keys = sorted((folder/"keyframes").glob(f"{eid}_*.png"))
        if not keys or not phases:
            raise RuntimeError(f"Missing review images for {eid}")
        # Keep grasp and place attempts visible when the task reaches them.
        choices = [phases[0]]
        for term in ("detections", "_grasp", "_lift", "_place_attempt", "_release", "_pull"):
            for p in phases:
                if term in p.stem and p not in choices:
                    choices.append(p)
        choices += [p for p in (keys[1],keys[-1]) if p not in choices]
        sheet = Image.new("RGB",(640,175*((len(choices)+1)//2)), "#161616")
        pen = ImageDraw.Draw(sheet)
        for j,p in enumerate(choices):
            x, y = (j%2)*320, (j//2)*175
            with Image.open(p) as im:
                im.thumbnail((318,148))
                sheet.paste(im,(x,y+22))
            pen.text((x+3,y+3),p.stem[:49],fill="white")
        sheet.save(phase_dir/"sheet.png")
        name = html.escape(eid)
        outcome = "success" if row["success_1_5x"] else html.escape(row["failure_cluster"])
        blocks.append(f'<section><h2>{name} · {html.escape(row["task_key"])} · {outcome}</h2>'
                      f'<img loading="lazy" src="review/{name}/sheet.png">'
                      f'<p>{row["steps_taken"]} steps · <a href="videos/{name}.mp4">MP4</a> · '
                      f'<a href="review/{name}/perception.json">detections</a></p></section>')
    (folder/"review.html").write_text('<!doctype html><meta charset="utf-8"><title>CaP review</title>'
        '<style>body{font:15px system-ui;max-width:800px;margin:2rem auto}img{max-width:100%}</style>'
        '<h1>CaP dev review</h1>'+''.join(blocks))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
