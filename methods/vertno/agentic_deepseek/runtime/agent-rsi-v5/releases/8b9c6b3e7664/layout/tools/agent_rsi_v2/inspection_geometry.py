"""Public RGB-D evidence for re-observing a partially read package."""
import re

import numpy as np


def partial_label_view(product, reading):
    """A measured word fragment may direct the camera, but cannot name the object."""
    if (reading.get("product") is not None or reading.get("reason") != "insufficient_readable_evidence"
            or reading.get("model_category") not in (product, "unknown")):
        return None
    first, second = product.split()
    text = " ".join([str(reading.get("visible_words", ""))] +
                    [str(v.get("text", "")) for v in reading.get("ocr", []) if v.get("score",0) >= .75])
    words = set(re.findall(r"[a-z]+", text.lower()))
    corroborating = any(len(v) >= 2 and (second.startswith(v) or second.endswith(v)) for v in words)
    clues = [(len(v), v, turn) for v in words for start, turn in ((True,20.),(False,-20.))
             if (4 <= len(v) < len(first) or (len(v) == 3 and corroborating and reading.get("model_category")==product))
             and (first.startswith(v) if start else first.endswith(v))]
    if not clues or len({turn for _, _, turn in clues}) != 1:
        return None
    _, fragment, turn = max(clues)
    return fragment, turn


def partial_text_coverage(product, reading):
    """Count distinct word positions seen in each expected word, only for selecting a view."""
    tokens=set(re.findall(r"[a-z]+",str(reading.get("visible_words","")).lower()))
    for line in reading.get("ocr",[]):
        if line.get("score",0)>=.75:
            tokens.update(re.findall(r"[a-z]+",str(line.get("text","")).lower()))
    return sum(max((len(w) for w in tokens if len(w)>=2 and (word.startswith(w) or word.endswith(w))),default=0)
               for word in product.split())


def observed_azimuth_step(previous, direction):
    """Use the actual signed movement between calibrated camera rays in the table plane."""
    a=np.asarray(previous,dtype=float);b=np.asarray(direction,dtype=float)
    if min(np.linalg.norm(a),np.linalg.norm(b))<.03:return None
    degrees=float(np.rad2deg(np.arctan2(a[0]*b[1]-a[1]*b[0],a@b)))
    if not 7.<=abs(degrees)<=65.:return None
    return float(np.sign(degrees)*np.clip(abs(degrees),12.,30.))


def wrist_on_basket(wrist_mask, basket_mask, obs, eye, hand_rotation):
    """Back-project a wrist component and independently verify it on the fixed-view basket surface."""
    iw = obs.get("camera_intrinsics",{}).get("wrist")
    if iw is None:
        iw = obs.get("camera_intrinsics",{}).get("robot0_eye_in_hand")
    ik = obs.get("camera_intrinsics",{}).get("agentview")
    extrinsic = obs.get("camera_extrinsics",{}).get("agentview")
    wrist = obs.get("depth",{}).get("wrist")
    fixed = obs.get("depth",{}).get("agentview")
    if any(v is None for v in (wrist_mask,basket_mask,iw,ik,extrinsic,wrist,fixed)):
        return None
    iw, ik, transform = map(np.asarray, (iw,ik,extrinsic))
    wrist, fixed = np.asarray(wrist).squeeze(), np.asarray(fixed).squeeze()
    if (iw.shape!=(3,3) or ik.shape!=(3,3) or transform.shape!=(4,4)
            or wrist.shape!=wrist_mask.shape or fixed.shape!=basket_mask.shape):
        return None
    y,x = np.nonzero(wrist_mask)
    if len(x)<24:
        return None
    # Retain coverage across the component at a bounded cost.
    indices = np.linspace(0,len(x)-1,min(1024,len(x)),dtype=int)
    x,y=x[indices],y[indices]; z=wrist[y,x]
    valid=np.isfinite(z)&(z>.02)&(z<2.)
    if valid.sum()<24 or valid.mean()<.85:
        return None
    x,y,z=x[valid],y[valid],z[valid]
    hand=np.column_stack((-(y-iw[1,2])*z/iw[1,1],-(x-iw[0,2])*z/iw[0,0],z))
    world=eye+hand@hand_rotation.T
    pc=(world-transform[:3,3])@transform[:3,:3]
    front=pc[:,2]>.02
    uv=np.zeros((len(pc),2),dtype=int)
    uv[front]=np.rint(pc[front,:2]/pc[front,2,None]*[ik[0,0],ik[1,1]]+[ik[0,2],ik[1,2]]).astype(int)
    u,v=uv.T;inside=front&(u>=0)&(v>=0)&(u<fixed.shape[1])&(v<fixed.shape[0])
    if inside.sum()<24 or inside.mean()<.85:
        return None
    xfix,yfix=u[inside],v[inside]
    agrees=basket_mask[yfix,xfix]&(np.abs(fixed[yfix,xfix]-pc[inside,2])<=.010)
    n=int(agrees.sum())
    if n<24 or n/len(pc)<.85:
        return None
    return {"observed_wrist_rays":int(len(pc)), "basket_depth_matches":n, "fraction":round(n/len(pc),3)}
