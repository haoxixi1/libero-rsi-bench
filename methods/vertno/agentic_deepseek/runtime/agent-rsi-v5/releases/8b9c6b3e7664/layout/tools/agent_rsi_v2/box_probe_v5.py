"""One offline official SAM 3.1 box-prompt assay on a frozen public image; no simulator reset."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from ultralytics.models.sam import SAM3SemanticPredictor


def main(folder, checkpoint):
    meta=json.loads((folder/"public.json").read_bytes())
    if meta["step"]!=22 or folder.name!="public-r8-p06-step22":
        raise ValueError("Expected the registered public replay")
    rgb=np.array(Image.open(folder/"wrist.png"))
    k=np.load(folder/"geometry.npz",allow_pickle=False)["camera_intrinsics_wrist"]
    points=np.load(folder/"segmentation.npz",allow_pickle=False)["agentview_0_points"]
    hand=Rotation.from_quat(meta["eef_quat"]).as_matrix()
    eye=np.asarray(meta["eef_pos"])+hand@np.array([.05,0,-.097])
    camera=hand@np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    rays=(points-eye)@camera
    rays=rays[rays[:,2]>.02]
    uv=rays[:,:2]/rays[:,2,None] * np.array([k[0,0],k[1,1]]) + k[:2,2]
    lo,hi=np.quantile(uv,[.025,.975],axis=0)
    lo=np.maximum(0,lo);hi=np.minimum([rgb.shape[1]-1,rgb.shape[0]-1],hi)
    if np.any(hi-lo<4):raise ValueError("Insufficient projected fixed-view support")
    public_box=[*lo,*hi]
    upbox=[rgb.shape[1]-1-hi[0],lo[1],rgb.shape[1]-1-lo[0],hi[1]]
    # The locked service feeds upright mirrored BGR arrays to the same predictor.
    p=SAM3SemanticPredictor(overrides=dict(model=str(checkpoint),device="cuda:0",conf=.25,
                            task="segment",mode="predict",verbose=False,save=False,retina_masks=True))
    p.set_image(np.ascontiguousarray(rgb[:,::-1,::-1]))
    result={"public_prompt_xyxy":public_box,"basis":"quantiles of the real fixed SAM mask reprojected via public FK",
            "pure_text_candidates_in_live_service":0,"conditions":{}}
    for label,kw in (("positive_box",dict(bboxes=[upbox],labels=[1])),
                     ("box_with_noun",dict(bboxes=[upbox],labels=[1],text=["basket"]))):
        prediction=p(**kw)[0]
        masks=[] if prediction.masks is None else prediction.masks.data.detach().cpu().numpy()
        rows=[]
        for i,mask in enumerate(masks):
            public=np.ascontiguousarray(mask[:,::-1]>.5)
            yy,xx=np.nonzero(public)
            if not len(xx):continue
            rows.append(dict(area=int(len(xx)),bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                             score=float(prediction.boxes.conf[i])))
            Image.fromarray(public.astype("uint8")*255).save(folder/(label+"-"+str(i)+".png"))
        result["conditions"][label]=rows
    (folder/"box-prompt-result.json").write_text(json.dumps(result,indent=1))
    print(json.dumps(result))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
