"""Test whether a present public depth fragment is still on the previously grounded physical surface."""
import numpy as np
from scipy.spatial import cKDTree


def stationary_fragment(reference,current,*,partial=False):
    old=np.asarray(reference,dtype=float);new=np.asarray(current,dtype=float)
    if any(p.ndim!=2 or p.shape[1]!=3 or len(p)<64 or not np.isfinite(p).all() for p in (old,new)):return None
    if partial and len(new)>.85*len(old):return None
    # Keep a measured lower boundary. A mid-height strip on a round wall alone cannot distinguish sliding from occlusion.
    if abs(np.quantile(old[:,2],.02)-np.quantile(new[:,2],.02))>.008:return None
    distances=cKDTree(old).query(new)[0]
    close=new[distances<=.004]
    if len(close)<64 or len(close)<.90*len(new):return None
    if np.any(np.ptp(close,axis=0)<np.array([.021,.021,.022])):return None
    if len(np.unique(np.floor(close/.007).astype(int),axis=0))<28:return None
    return {"observed_points":len(new),"matched_points":len(close),"p90_m":float(np.quantile(distances,.90))}


def bowl_fragment(reference,instances,excluded):
    """An already grounded bowl can survive a new segmentation number. Keep conflicting named objects separate."""
    matches=[]
    for obj in instances:
        if obj.get("id") in excluded or obj.get("label")=="plate":continue
        labels=set(obj.get("categories",[]))|{obj.get("label")}
        if not labels.intersection({"bowl","black bowl","small dipping bowl"}):continue
        measured=stationary_fragment(reference,obj.get("points",[]))
        if measured:matches.append((obj,measured))
    return matches[0] if len(matches)==1 else None
