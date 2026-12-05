"""Measured local support for a shallow, uneven basin floor under an upright payload."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError, cKDTree


@lru_cache(maxsize=32)
def coverage_sites(radius):
    ticks=np.arange(-radius,radius+.004,.004)
    samples=np.stack(np.meshgrid(ticks,ticks),axis=-1).reshape(-1,2)
    angles=np.arange(32)*np.pi/16
    rim=radius*np.column_stack((np.cos(angles),np.sin(angles)))
    return np.vstack((samples[np.linalg.norm(samples,axis=1)<radius],rim))


class LocalBasket:
    """Use measured height over the entire base and nearby contact points that surround its centre."""
    def __init__(self, base, observed, assigned, radius):
        self.base=base
        self.radius=radius
        self.xyz=np.asarray(observed)
        self.xy_tree=cKDTree(self.xyz[:,:2])
        self.floor_tree=cKDTree(assigned)
        # Objects above the possible liner and depressions below its base keep their veto.
        unsafe=(self.xyz[:,2]>base.support_z+.012)|(self.xyz[:,2]<base.support_z-.006)
        self.unsafe_tree=cKDTree(self.xyz[unsafe,:2]) if unsafe.any() else None
        self.memo={}
        self.catalog=None

    def __getattr__(self, name):
        return getattr(self.base,name)

    def _fit(self,xy):
        r=self.radius
        if self.margin(xy)<r+.003:return None
        if self.unsafe_tree is not None and self.unsafe_tree.query(xy)[0]<r+.003:return None
        ids=self.xy_tree.query_ball_point(xy,r+.003)
        if len(ids)<40:return None
        patch=self.xyz[ids]
        if np.ptp(patch[:,2])>.012:return None
        gaps=self.xy_tree.query(xy+coverage_sites(r))[0]
        if gaps.max()>.0048:return None
        # A slab hovering over the observed lining has no local, matching floor contacts.
        near_seed=self.floor_tree.query(patch)[0]<.004
        if near_seed.sum()<16:return None
        centered=patch[:,:2]-xy
        touches_disk=np.linalg.norm(centered,axis=1)<=r
        disk=patch[touches_disk];rel=centered[touches_disk]
        # A connected surface must vary continuously. Keep the observed jump at a ledge
        # or a separate obstacle, even when its absolute height is near that of the base.
        tree=cKDTree(patch[:,:2])
        _,neighbors=tree.query(patch[:,:2],k=6)
        dd=np.linalg.norm(patch[neighbors,:2]-patch[:,None,:2],axis=2)
        dz=abs(patch[neighbors,2]-patch[:,None,2])
        if np.any((dd<=.0035)&(dz>.0045)):return None
        # Lowest nonpenetrating plane at the object's centre. The slope is unrestricted
        # in the fit so a steep ramp cannot be made feasible by clipping its angle.
        calc=linprog([0.,0.,1.],A_ub=-np.column_stack((rel,np.ones(len(rel)))),
                     b_ub=-disk[:,2],bounds=[(None,None)]*3,method="highs")
        if not calc.success:return None
        slopes=calc.x[:2];height=float(calc.x[2]);tangent=float(np.linalg.norm(slopes))
        if tangent>np.tan(np.deg2rad(9)):return None
        distances=rel@slopes+height-disk[:,2]
        contacts=rel[distances<=.0015]
        if len(contacts)<6:return None
        try:poly=ConvexHull(contacts)
        except QhullError:return None
        margin=float(-poly.equations[:,2].max())
        # Only admit a broad support region. Include the gravity-line shift of an
        # upright can with its centre of mass up to two footprint radii above the base.
        if margin<max(.006,.002+2*r*tangent):return None
        return float(patch[:,2].max()),float(patch[:,2].min()),margin,tangent

    def measurement(self,xy):
        key=tuple(float(a) for a in xy)
        if key not in self.memo:self.memo[key]=self._fit(np.asarray(xy))
        return self.memo[key]

    def support_height(self,xy):
        hit=self.measurement(xy)
        return None if hit is None else hit[0]

    def support_interval(self,xy):
        hit=self.measurement(xy)
        return None if hit is None else (hit[1],hit[0])

    def supports(self,xy,radius,*,check_obstacles=True):
        return abs(radius-self.radius)<.00001 and self.measurement(xy) is not None

    def candidate_sites(self,footprint,occupied=()):
        if abs(footprint-self.radius)>.00001:return self.base.candidate_sites(footprint,occupied)
        if self.catalog is None:
            lo,hi=self.hull.min(0),self.hull.max(0)
            grid=np.mgrid[lo[0]:hi[0]:.002,lo[1]:hi[1]:.002].reshape(2,-1).T
            margins=self.margin(grid)-footprint
            interior=margins>=.003
            clear=interior.copy()
            if self.unsafe_tree is not None:clear[interior]=self.unsafe_tree.query(grid[interior])[0]>=footprint+.003
            choices=[]
            for xy,margin in zip(grid[clear],margins[clear]):
                fit=self.measurement(xy)
                if fit is not None:choices.append((xy,float(margin),fit))
            self.catalog=choices,dict(grid=len(grid),edge=int((~interior).sum()),obstacle=int((interior&~clear).sum()),
                                      support=int(clear.sum())-len(choices),occupied=0,feasible=0)
        choices,summary=self.catalog;counts=summary.copy();feasible=[]
        for xy,margin,fit in choices:
            clearance=min((float(np.linalg.norm(xy-p))-other-footprint for p,other in occupied),default=np.inf)
            if clearance<.004:counts["occupied"]+=1;continue
            feasible.append((xy,margin,clearance))
        counts["feasible"]=len(feasible)
        return feasible,counts

    def spot(self,footprint,occupied=(),reserve_slot=False):
        if reserve_slot or abs(footprint-self.radius)>.00001:
            return type(self.base).spot(self,footprint,occupied,reserve_slot)
        sites,_=self.candidate_sites(footprint,occupied)
        if not sites:return None
        # Prefer centres buffered on all sides by other measured, feasible landing sites.
        # A centre's robustness matters when the arm reaches it with a small tracking error.
        loc=np.array([v[0] for v in sites]);tree=cKDTree(loc)
        return max(sites,key=lambda v:(len(tree.query_ball_point(v[0],.0061)),self.measurement(v[0])[2]))[0]


def local_basket(base,views,rim,radius,opening_test):
    if not .015<=radius<=.07 or base.support_z is None or len(views)<2:return base
    witnessed=[];material=[]
    for eye,world,own in views:
        visible=world[opening_test(world,eye,rim)]
        measured=own[opening_test(own,eye,rim)]
        if len(visible):witnessed.append(visible)
        if len(measured):
            low=measured[abs(measured[:,2]-base.support_z)<=.006]
            if len(low)>=32:material.append(low)
    if not witnessed or not material:return base
    local=LocalBasket(base,np.vstack(witnessed),np.vstack(material),radius)
    return local if local.spot(radius) is not None else base
