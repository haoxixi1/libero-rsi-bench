"""Draw only the eight preregistered public candidates and the one public P06 mask."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image, ImageDraw


def main(branch):
    folder=branch/"evidence"
    main=json.loads((folder/"bowl-8-v2.json").read_bytes())["rows"]
    first=json.loads((folder/"bowl-first-v2.json").read_bytes())["rows"]
    data=sorted([r for r in main if r["step"]==0]+first,key=lambda r:r["public_start"])
    study=branch.parent/"agent-rsi-v3/v4/runs/formal-v3"
    canvas=Image.new("RGB",(4*284,2*297),"white")
    for i,row in enumerate(data):
        original=(folder/"bowl-first"/row["public_start"]/"agentview.png" if row in first else
                  study/"trials"/str(row["public_trial"])/"before/agentview.png")
        panel=Image.open(original).convert("RGB")
        relation=row["relation"]; draw=ImageDraw.Draw(panel)
        for key,color in (("target_id","lime"),("first_id","cyan"),("second_id","yellow")):
            target=relation[key]
            obj=next((v for v in row["fixed_candidates"] if v["id"]==target),None)
            if obj:
                rect=obj["bbox"]
                draw.rectangle(rect,outline=color,width=2)
                draw.text((rect[0],max(1,rect[1]-11)),str(target),fill=color)
        x=(i%4)*284;y=(i//4)*297
        canvas.paste(panel,(x,y+33))
        draw=ImageDraw.Draw(canvas)
        draw.text((x+3,y+1),f"{row['public_start']}  step {row['step']}  {relation['status']}",fill="black")
        draw.text((x+3,y+14),"green=bowl  cyan=plate  yellow=ramekin",fill="black")
    canvas.save(folder/"public-bowl-eight-initial.png")
    out=folder/"public-r8-p06-step22"
    obs=np.array(Image.open(out/"wrist.png").convert("RGB"))
    stack=Image.new("RGB",(3*256,286),"white")
    for i,name in enumerate((None,"positive_box","box_with_noun")):
        rgb=obs.copy()
        if name:
            path=out/(name+"-0.png")
            if path.exists():
                m=np.array(Image.open(path))>0
                rgb[m]=(.55*rgb[m]+.45*np.array([0,255,80])).astype(np.uint8)
        p=Image.fromarray(rgb)
        stack.paste(p,(i*256,24))
        ImageDraw.Draw(stack).text((i*256+4,3),name or "original public wrist",fill="black")
    stack.save(folder/"sam-box-panel.png")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
