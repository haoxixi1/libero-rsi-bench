"""Register an open basket in public RGB-D. No task coordinates or simulator objects."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

try:
    from contracts import PandaIK, measured_pose
    from panda_self_depth import public_panda_surface, self_matches
    from providers import grasp_geometry as geom
    from providers.local_support import LocalBasket
except ModuleNotFoundError as exc:
    if exc.name != 'contracts':
        raise
    from agent_rsi_v3.contracts import PandaIK, measured_pose
    from agent_rsi_v3.panda_self_depth import public_panda_surface, self_matches
    from agent_rsi_v3.providers import grasp_geometry as geom
    from agent_rsi_v3.providers.local_support import LocalBasket


def wrist_camera(obs):
    pose = measured_pose(obs)
    t = np.eye(4)
    t[:3, :3] = pose[:3, :3] @ np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    t[:3, 3] = pose[:3, 3] + pose[:3, :3] @ [.05, 0., -.097]
    return t


def depth_grid(depth, k, pose):
    d = np.asarray(depth, dtype=float).squeeze()
    k = np.asarray(k, dtype=float)
    pose = np.asarray(pose, dtype=float)
    if d.ndim != 2 or k.shape != (3, 3) or pose.shape != (4, 4) or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Expected calibrated metric depth and a camera pose")
    y, x = np.indices(d.shape)
    rays = np.stack(((x-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], np.ones_like(d)), axis=-1)
    xyz = rays * d[..., None] @ pose[:3, :3].T + pose[:3, 3]
    xyz[~np.isfinite(d) | (d <= .02) | (d >= 3.)] = np.nan
    return xyz


def fixed_prompt_points(obs, fixed):
    """Use segmented pixels in production. A recorded box only proposes 3-D matches."""
    pts = geom.points(fixed)
    if len(pts) >= 24:
        return pts, 'fixed_segment'
    grid = depth_grid(obs['depth']['agentview'], obs['camera_intrinsics']['agentview'],
                      obs['camera_extrinsics']['agentview'])
    mask = geom.mask(fixed)
    if mask is not None and mask.shape == grid.shape[:2]:
        pts = grid[mask]
        return pts[np.isfinite(pts).all(1)], 'fixed_mask'
    box = fixed.get('bbox')
    if box is None or len(box) != 4:
        return np.empty((0, 3)), 'no_fixed_prompt'
    h, w = grid.shape[:2]
    x0, y0, x1, y1 = np.clip(np.asarray(box, int), 0, [w,h,w,h])
    pts = grid[y0:y1, x0:x1].reshape(-1, 3)
    return pts[np.isfinite(pts).all(1)], 'fixed_box_depth'


def _sectors(points, center):
    return ((points[:, 0] > center[0]).astype(int)*2 + (points[:, 1] > center[1]))


def _covered(points, center, count=3):
    return np.count_nonzero(np.bincount(_sectors(points, center), minlength=4) >= count)


def fixed_agreement(reference, edge, center):
    """Count distinct 5-mm sites independently seen at the same XYZ in both views."""
    if len(reference) < 12 or len(edge) < 12:
        return 0
    near = edge[cKDTree(reference).query(edge)[0] <= .008]
    if len(near) < 12 or _covered(near, center) < 2:
        return 0
    return len(np.unique(np.round(near / .005).astype(int), axis=0))


def compatible_basket(reference, rim, floor_z):
    """Compare the physical envelope in world metres. Opposite visible walls are allowed."""
    poly, planes, top = rim
    if len(reference)<24:
        return False
    margin=-(reference[:,:2] @ planes[:,:2].T + planes[:,2]).max(1)
    middle=(poly.min(0)+poly.max(0))*.5
    upper=reference[abs(reference[:,2]-top)<.014]
    if len(upper)<12:
        return False
    upper_margin=-(upper[:,:2] @ planes[:,:2].T + planes[:,2]).max(1)
    # A fixed-camera proposal sitting beside the wrist basin may brush one
    # edge. Its upper material would mostly extend outside the proposed mouth.
    if np.mean(upper_margin<-.018)>.23:
        return False
    upper=upper[abs(upper_margin)<.018]
    walls=reference[(abs(margin)<.022)&(reference[:,2]<top-.018)&(reference[:,2]>floor_z-.014)]
    return (len(upper)>=12 and _covered(upper,middle)>=2 and len(walls)>=12
            and np.ptp(walls[:,2])>=.018)


@dataclass
class BasketObservation:
    rim: tuple
    edge: np.ndarray
    lining: np.ndarray
    floor: np.ndarray
    floor_z: float
    agreement: int


def _inspect_cavity(component, hole, grid, fixed, level):
    # Closing may bridge a small missing depth pixel. The outer contour, walls,
    # footprint, heights and cross-view agreement use actual points only.
    live = np.isfinite(grid).all(axis=2)
    edge = grid[component & live & (abs(grid[..., 2]-level) <= .008)]
    lining = grid[hole & live]
    if len(edge) < 32 or len(lining) < 80 or len(lining) < .78*hole.sum():
        return None, 'wrist_depth_incomplete'
    try:
        hull = ConvexHull(edge[:, :2]); polygon = edge[hull.vertices, :2]
    except QhullError:
        return None, 'rim_degenerate'
    top = float(np.median(edge[:, 2])); rim = polygon, hull.equations, top
    center = (polygon.min(0)+polygon.max(0))*.5
    agreement = fixed_agreement(fixed, edge, center)
    low = float(np.quantile(lining[:, 2], .08))
    span = top-low
    if not .032 <= span <= .22:
        return None, 'no_recess_below_rim'
    if not compatible_basket(fixed,rim,low):
        return None, 'no_cross_view_registration'
    for fraction in (.25, .5, .75):
        wall = lining[abs(lining[:, 2]-(low+span*fraction)) < max(.005, span*.11)]
        if len(wall) < 16 or _covered(wall, center) < 3:
            return None, 'sidewall_continuity_unknown'
    # The base is a measured low patch that the sidewall joins. Through-opening
    # visibility and per-footprint support are checked separately below.
    seed = lining[abs(lining[:, 2]-low) <= .005]
    if len(seed) < 48 or _covered(seed, center) < 3:
        return None, 'floor_coverage_unknown'
    # A horizontal slice of inclined walls also occupies four quadrants, but
    # forms a ring with no locally observed two-dimensional patch underneath.
    tree=cKDTree(seed[:,:2]); pivot=np.unique(np.round(seed[:,:2]/.005),axis=0)*.005
    angles=np.arange(12)*np.pi/6
    disk=.010*np.column_stack((np.cos(angles),np.sin(angles)))
    covered=tree.query(pivot[:,None,:]+disk[None,:,:])[0].max(1)<.0045
    if not np.any(covered & (tree.query(pivot)[0]<.004)):
        return None,'floor_coverage_unknown'
    return BasketObservation(rim, edge, lining, seed, float(np.median(seed[:, 2])), agreement), None


def _partial_mouth(grid,fixed,level):
    """Use measured rim arcs and the observed recess when the arc has a visible gap."""
    fixed_top=fixed[abs(fixed[:,2]-level)<.015]
    if len(fixed_top)<12:
        return None,'fixed_upper_surface_missing'
    lo,hi=np.quantile(fixed_top[:,:2],[.02,.98],axis=0)
    pad=.012+.30*(hi-lo)
    local=np.all((grid[:,:,:2]>=lo-pad)&(grid[:,:,:2]<=hi+pad),axis=2)
    band=local&(abs(grid[:,:,2]-level)<.008)
    ring=grid[band]
    if len(ring)<32:
        return None,'wrist_rim_arcs_missing'
    try:
        h=ConvexHull(ring[:,:2]); polygon=ring[h.vertices,:2]
    except QhullError:
        return None,'rim_degenerate'
    center=(polygon.min(0)+polygon.max(0))*.5
    # Only actual edge samples count for angular coverage, including across
    # disconnected arcs. An unseen side never creates an extrapolated footprint.
    eq=h.equations
    edge_margin=-(ring[:,:2]@eq[:,:2].T+eq[:,2]).max(1)
    boundary=ring[edge_margin < .008]
    if len(boundary)<24:
        return None,'wrist_rim_arcs_missing'
    angle=np.sort(np.arctan2(boundary[:,1]-center[1],boundary[:,0]-center[0]))
    if np.diff(np.r_[angle,angle[0]+2*np.pi]).max()>2*np.pi/3:
        return None,'wrist_rim_arcs_missing'
    m=np.full(local.shape,-np.inf)
    m[local]=-(grid[local,:2]@eq[:,:2].T+eq[:,2]).max(1)
    inside=local&(m>.005)&(grid[:,:,2]<level-.008)
    return _inspect_cavity(band,inside,grid,fixed,level)


def register_basin(grid, fixed):
    """Find a connected wrist-depth rim enclosing a lower surface. Fixed-view
    points propose heights and must independently match the wrist rim in XYZ."""
    fixed = np.asarray(fixed, dtype=float)
    if len(fixed) < 24:
        return None, {'status': 'no_fixed_prompt'}
    z = grid[..., 2]
    levels = np.unique(np.round(np.quantile(fixed[:, 2], [.88,.94,.98])/.003)*.003)
    best = None
    rejected = {}
    masks = []
    for level in levels:
        near = np.isfinite(z) & (abs(z-level) < .008)
        comps, count = ndimage.label(ndimage.binary_closing(near, iterations=2))
        for index, region in enumerate(ndimage.find_objects(comps), 1):
            if region is None:
                continue
            component = comps[region] == index
            if component.sum() < 32:
                continue
            holes, n = ndimage.label(ndimage.binary_fill_holes(component) & ~component)
            for hid in range(1, n+1):
                inner = holes == hid
                if inner.sum() < 80:
                    continue
                candidate, cause = _inspect_cavity(component, inner, grid[region], fixed, level)
                if candidate is None:
                    rejected[cause] = rejected.get(cause, 0)+1
                    continue
                signature = candidate.rim[0].mean(0)
                masks.append(signature)
                if best is None or candidate.agreement > best.agreement:
                    best = candidate
    if best is None:
        for level in levels:
            candidate,cause=_partial_mouth(grid,fixed,level)
            if candidate is not None:
                masks.append(candidate.rim[0].mean(0))
                if best is None or candidate.agreement>best.agreement:
                    best=candidate
            else:
                rejected[cause]=rejected.get(cause,0)+1
    if best is not None:
        # Multiple rim heights for the same physical opening are common. Two
        # spatially distinct registered basins in one prompt remain ambiguous.
        middle = best.rim[0].mean(0)
        size = np.ptp(best.rim[0],axis=0).min()
        if any(np.linalg.norm(c-middle) > size*.5 for c in masks):
            return None, {'status':'ambiguous_baskets','registered':len(masks)}
        return best, {'status':'registered','matched_sites':best.agreement,
                      'floor_points':len(best.floor),'floor_z_m':best.floor_z,'rim_z_m':best.rim[2]}
    return None, {'status': 'no_registered_basin', 'rejected': rejected}


def pair_sites(first,second,min_distance):
    """The most distant pair of two finite point sets lies on both convex hulls."""
    def extremes(items):
        points=np.asarray([row[0] for row in items])
        if len(points)>2:
            try:
                return points[ConvexHull(points).vertices]
            except QhullError:
                axis=np.argmax(np.ptp(points,axis=0))
                return points[[np.argmin(points[:,axis]),np.argmax(points[:,axis])]]
        return points
    a,b=extremes(first),extremes(second)
    if not len(a) or not len(b):return None
    distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    i,j=np.unravel_index(np.argmax(distances),distances.shape)
    return (a[i],b[j]) if distances[i,j]>=min_distance else None


def observed_footprint(obj):
    # Match the course skill's pre-grasp estimate. Once held, use the actual
    # carried footprint, since the wrist may have changed the object's attitude.
    points=geom.points(obj)
    if len(points)<10:return None
    lo,hi=np.quantile(points,[.03,.97],axis=0)
    return float(np.quantile(np.linalg.norm(points[:,:2]-(lo[:2]+hi[:2])*.5,axis=1),.97)+.002)


class RegisteredLocalBasket(LocalBasket):
    def spot(self,footprint,occupied=(),reserve_slot=False):
        if reserve_slot and not occupied and abs(footprint-self.radius)<.00001:
            choices,_=self.candidate_sites(footprint,occupied)
            pair=pair_sites(choices,choices,2*footprint+.006)
            return pair[0] if pair is not None else None
        return super().spot(footprint,occupied,reserve_slot)


def support_model(found, views, radius=None):
    """Preserve obstructing objects and unknown floor while testing actual footprints."""
    inside = np.vstack([v[1][geom.through_opening(v[1], v[0], found.rim)] for v in views])
    patches=[]
    for eye,_,material in views:
        low=material[abs(material[:,2]-found.floor_z)<=.005]
        patches.append(low[geom.through_opening(low,eye,found.rim)])
    assigned=np.vstack(patches)
    if len(assigned) < 24:
        return None
    try:
        floor_hull = ConvexHull(assigned[:, :2])
    except QhullError:
        return None
    polygon, planes, top = found.rim
    # Surfaces above the lip are also obstructions if vertically inside it.
    blocks = [inside[abs(inside[:, 2]-found.floor_z) > .008, :2]]
    for _, world, _ in views:
        high = world[world[:,2] >= top-.008]
        if len(high):
            blocks.append(high[(high[:,:2] @ planes[:,:2].T + planes[:,2]).max(1)<-.004,:2])
    box = geom.Container(polygon, planes, found.floor_z, top, floor_hull.equations, assigned[:,:2], True,
                         np.vstack(blocks))
    if radius is not None and .015<=radius<=.07:
        # Reuse the original 2-mm search: entire projected base covered, local
        # height variation bounded and contact hull enclosing the object's centre.
        above=[np.column_stack((q,np.full(len(q),top))) for q in blocks[1:] if len(q)]
        return RegisteredLocalBasket(box,np.vstack([inside,*above]),assigned,radius)
    return box


def consistent_rims(first,second):
    if abs(first[2]-second[2])>.010:return False
    angles=np.arange(16)*np.pi/8
    normals=np.stack((np.cos(angles),np.sin(angles)))
    return np.max(abs((first[0]@normals).max(0)-(second[0]@normals).max(0)))<=.016


def survey_advice(found,views,tried):
    """Point the next offset toward the least observed third of the usable basin."""
    poly=found.rim[0];center=(poly.min(0)+poly.max(0))*.5
    span=np.ptp(poly,axis=0)
    offsets={'center':(0.,0.),'near':(0.,-.22),'far':(0.,.22),'left':(-.22,0.),'right':(.22,0.)}
    low=[]
    for eye,_,surface in views:
        material=surface[abs(surface[:,2]-found.floor_z)<=.012]
        low.append(material[geom.through_opening(material,eye,found.rim),:2])
    floor=np.vstack(low)
    cells=np.unique(np.round(floor/.005),axis=0)*.005
    scores={}
    for name,offset in offsets.items():
        if name in tried:continue
        goal=center+np.asarray(offset)*span
        scaled=(cells-goal)/np.maximum(span,.001)
        scores[name]=int(np.count_nonzero(np.linalg.norm(scaled,axis=1)<.21))
    return {'next_survey_side': min(scores,key=scores.get) if scores else None,
            'observed_floor_cells_by_side':scores,'surveyed_or_attempted_sides':sorted(tried)}


class BasketSkillsMixin:
    """Install before Skills in the MRO. Existing motion, grasp and release checks still run."""
    def observe_container(self,container_id,side='center'):
        if not hasattr(self,'_v5_survey_sides'):self._v5_survey_sides={}
        self._v5_survey_sides.setdefault(container_id,set()).add(side)
        self._v5_basket_note={}
        return super().observe_container(container_id,side)

    def _remember_basin(self,tid,identity,found,view):
        if not hasattr(self,'_v5_baskets'):self._v5_baskets={}
        previous=self._v5_baskets.get(tid)
        views=[]
        if (previous and previous[0]==identity and abs(previous[1].floor_z-found.floor_z)<=.006
                and consistent_rims(previous[1].rim,found.rim)):
            views=[v for v in previous[2] if np.linalg.norm(v[0]-view[0])>.006]
        self._v5_baskets[tid]=(identity,found,[*views[-3:],view])
        self._v5_support_by_step={}

    def _survey_sample(self, tid, fixed, payload=None):
        original = super()._survey_sample(tid, fixed, payload)
        if original is not None:
            previous=getattr(self,'_v5_baskets',{}).get(tid)
            if previous and previous[0]==fixed.get('id') and consistent_rims(previous[1].rim,original[0]):
                self._remember_basin(tid,previous[0],previous[1],original[1])
            elif previous:
                self._v5_baskets.pop(tid)
            return original
        obs = self.obs
        intr = obs.get('camera_intrinsics',{}).get('robot0_eye_in_hand',obs.get('camera_intrinsics',{}).get('wrist'))
        depth = obs.get('depth',{}).get('wrist')
        if intr is None or depth is None:
            self._v5_basket_note = {'status':'wrist_calibration_or_depth_missing'}
            return None
        camera = wrist_camera(obs)
        grid = depth_grid(depth,intr,camera)
        finite=np.isfinite(grid).all(2)
        if isinstance(self.ik,PandaIK):
            cam=dict(obs,depth={'agentview':depth},camera_intrinsics={'agentview':intr},camera_extrinsics={'agentview':camera})
            robot=public_panda_surface(finite.shape).render(cam)
            grid[finite] = np.where(self_matches(cam,grid[finite],robot)[:,None],np.nan,grid[finite])
        if payload is not None and self.held is not None:
            center=geom.center(payload)
            if center is None:
                self._v5_basket_note = {'status':'payload_location_unknown'}
                return None
            z=float(obs['eef_pos'][2]); held=self.held
            occluded=(np.linalg.norm(grid[:,:,:2]-center[:2],axis=2)<=held.radius+.005)
            occluded &= (grid[:,:,2]>=z-held.below[1]-.005)&(grid[:,:,2]<=z+held.above+.005)
            grid[occluded]=np.nan
        fixed_points,source=fixed_prompt_points(obs,fixed)
        found,details=register_basin(grid,fixed_points)
        details['prompt_source']=source
        wrist=self._scene('wrist',('basket',))['instances']
        details['wrist_basket_candidates']=sum(geom.matches(item,'basket') for item in wrist)
        self._v5_basket_note=details
        self._placement_event(tid,'survey_geometry',details['status'],evidence=details)
        if found is None:
            return None
        world=grid[np.isfinite(grid).all(2)]
        view=(camera[:3,3],world,found.lining)
        self._remember_basin(tid,fixed.get('id'),found,view)
        return found.rim,view

    def _registered_container(self,tid,obj,moving_id,radius):
        saved=getattr(self,'_v5_baskets',{}).get(tid)
        if obj is not None and saved is not None and obj.get('id')==saved[0]:
            _,found,wrist_views=saved
            key=(tid,obj.get('id'),int(self.obs['step']),id(found),moving_id,radius)
            cached=getattr(self,'_v5_support_by_step',{})
            if key in cached:return cached[key]
            fixed,_=fixed_prompt_points(self.obs,obj)
            if compatible_basket(fixed,found.rim,found.floor_z) and geom.mask(obj) is not None:
                current=self._basket_world_view(obj,moving_id)
                box=support_model(found,[current,*wrist_views],radius)
                if box is not None:
                    self._v5_support_by_step={k:v for k,v in cached.items() if k[2]==key[2]}
                    self._v5_support_by_step[key]=box
                    return box
        return None

    def _container(self,tid,obj,moving_id=None):
        held=self.held
        placed=self.placed.get(moving_id)
        radius=held.radius if held else (placed.radius if placed and placed.container_id==tid else None)
        box=self._registered_container(tid,obj,moving_id,radius)
        if box is not None:return box
        return super()._container(tid,obj,moving_id)

    def _gap(self,query,reason,stage,tid=None,candidates=(),evidence=None):
        if query=='basket' and reason=='wrist basket outline did not register to the fixed camera':
            details=getattr(self,'_v5_basket_note',{})
            why=details.get('status','registration_unknown')
            reason='basket survey: '+why
            evidence=dict(evidence or {},**details)
        elif query=='basket' and 'no checked path' in reason:
            evidence=dict(evidence or {},status='no_checked_survey_path')
        return super()._gap(query,reason,stage,tid,candidates,evidence)

    def container_report(self,container_id,track_id=None):
        report=super().container_report(container_id,track_id)
        radius=report.get('radius_m')
        if track_id in self.names and not (self.held and self.held.track_id==track_id):
            target=self._track(track_id)
            if target is not None:
                radius=observed_footprint(target)
                report['radius_m']=radius
        memory=getattr(self,'_v5_baskets',{}).get(container_id)
        if memory and report.get('seen_floor'):
            report['registered_wrist_views']=len(memory[2])
            report.update(survey_advice(memory[1],memory[2],getattr(self,'_v5_survey_sides',{}).get(container_id,set())))
        if radius is None or not report.get('seen_floor'):
            return report
        obj=self._track(container_id)
        if obj is None:
            return report
        moving=track_id if self.held and self.held.track_id==track_id else None
        box=self._registered_container(container_id,obj,moving,radius) or self._container(container_id,obj,moving)
        if box is None:
            return report
        placed=tuple(t for t,p in self.placed.items() if t!=track_id and p.container_id==container_id)
        occupied=self._occupied(placed)
        report['occupied_tracks']=list(placed)
        if occupied is None:
            report.update(status='occupied_payload_unobserved',one_site=None,two_equal_sites=None)
            return report
        feasible,report['counts']=box.candidate_sites(radius,occupied)
        report['one_site']=bool(feasible)
        # Report whether two *additional* equal payloads can fit, also respecting
        # the positions of already placed objects. Place still checks actual motion.
        report['two_equal_sites']=pair_sites(feasible,feasible,2*radius+.006) is not None
        # A second package only gets its own footprint if it has actually been
        # identified and localized. An equal-radius hypothetical stays labelled.
        peer_results={}
        for peer in tuple(self.names):
            if peer in (track_id,container_id) or peer in self.placed or self.ids.get(peer)==self.ids.get(track_id):
                continue
            obj2=self._track(peer)
            if obj2 is None or not geom.matches(obj2,'can'):
                continue
            r2=observed_footprint(obj2)
            if r2 is None:continue
            alternate=self._registered_container(container_id,obj,moving,r2) or box
            second,_=alternate.candidate_sites(r2,occupied)
            pair=pair_sites(feasible,second,radius+r2+.006)
            peer_results[peer]={'radius_m':r2,'two_sites':pair is not None}
        report['measured_pairs']=peer_results
        if not feasible:
            counts=report['counts']
            report['landing_limit']=('occupied_payload' if counts.get('occupied') else
                'measured_obstruction' if counts.get('obstacle') and not counts.get('support') else
                'support_coverage' if counts.get('support') and not counts.get('obstacle') else
                'support_and_obstruction' if counts.get('support') and counts.get('obstacle') else 'edge_clearance')
        report['status']='measured' if feasible else 'no_measured_landing_site'
        return report
