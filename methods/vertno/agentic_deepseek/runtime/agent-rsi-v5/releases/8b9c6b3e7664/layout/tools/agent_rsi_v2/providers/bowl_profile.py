"""A padded surface of revolution for a measured circular bowl during its first vertical test lift."""
from itertools import combinations

import numpy as np


def circular_rim(points):
    if len(points)<64:return None
    top=float(np.quantile(points[:,2],.985))
    xy=points[points[:,2]>top-.004,:2]
    if len(xy)<24:return None
    fit=np.linalg.lstsq(np.column_stack((2*xy,np.ones(len(xy)))),(xy*xy).sum(1),rcond=None)[0]
    center=fit[:2];delta=xy-center
    radius=np.linalg.norm(delta,axis=1)
    angular=(np.arctan2(delta[:,1],delta[:,0])%(2*np.pi))*12/(2*np.pi)
    if (not .025<=np.median(radius)<=.095 or np.ptp(np.quantile(radius,[.03,.97]))>.006
            or np.count_nonzero(np.bincount(angular.astype(int),minlength=12)>=2)<11):return None
    return center,float(np.median(radius)),top


def outer_radius(points,center,height):
    ring=points[abs(points[:,2]-height)<=.0048]
    if len(ring)<20:return None
    delta=ring[:,:2]-center
    radial=np.linalg.norm(delta,axis=1)
    sectors=((np.arctan2(delta[:,1],delta[:,0])%(2*np.pi))*8/(2*np.pi)).astype(int)
    outer=float(radial.max())
    occupied=np.unique(sectors[radial>=outer-.006])
    if len(occupied)<3:return None
    # Within the certified band the fully revolved outer radius also covers the
    # rear surface that the fixed camera cannot see. Sparse bands stay cylindrical.
    return outer


class BowlProbe(tuple):
    def __new__(cls,original,reference,center,heights,radii):
        obj=super().__new__(cls,original);obj.reference=reference.copy();obj.center=center.copy()
        obj.heights=heights;obj.radii=radii
        return obj

    def occupied(self,points,pose,start,end,broad):
        delta=pose[:3,3]-self.reference[:3,3]
        if (end[2,3]<start[2,3] or np.linalg.norm(end[:2,3]-start[:2,3])>.001
                or np.linalg.norm(delta[:2])>.002 or np.linalg.norm(end[:3,:3]-self.reference[:3,:3])>.025):
            return broad
        z=points[:,2]-delta[2]
        ids=np.rint((z-self.heights[0])/.002).astype(int)
        possible=(ids>=0)&(ids<len(self.radii))
        out=broad.copy()
        rows=np.flatnonzero(possible)
        bound=self.radii[ids[rows]];rows=rows[np.isfinite(bound)]
        radial=np.linalg.norm(points[rows,:2]-delta[:2]-self.center,axis=1)
        out[rows]=radial<self.radii[ids[rows]]
        return out


def probe_payload(original,pose,views,identity):
    models=[]
    for view in views:
        if view.get("id")!=identity:continue
        surface=np.asarray(view["surface"]);fit=circular_rim(surface)
        if fit is not None:models.append((surface,fit,view["step"]))
    for (a,first,ta),(b,second,tb) in combinations(models,2):
        c1,r1,z1=first;c2,r2,z2=second
        if ta==tb or np.linalg.norm(c1-c2)>.003 or abs(r1-r2)>.003 or abs(z1-z2)>.003:continue
        low=max(a[:,2].min(),b[:,2].min());high=min(z1,z2)
        heights=np.arange(low,high+.001,.002)
        if len(heights)<8:continue
        radii=np.full(len(heights),np.nan)
        for i,h in enumerate(heights):
            s=outer_radius(a,c1,h);t=outer_radius(b,c2,h)
            if s is not None and t is not None and abs(s-t)<=.003:
                # 5 mm radial margin for observation, mask edge, and axis uncertainty.
                radii[i]=max(s,t)+.005+.5*np.linalg.norm(c1-c2)
        if np.isfinite(radii).sum()>=4:return BowlProbe(original,pose,(c1+c2)/2,heights,radii)
    return original
