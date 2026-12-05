"""Geometry from public RGB-D observations for the simulated Panda."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .vision_geometry import decode_mask


def points(instance):
    p = np.asarray(instance.get("points", []), dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        return np.empty((0,3))
    return p[np.isfinite(p).all(axis=1)]


def center(instance):
    p = points(instance)
    return np.median(p, axis=0) if len(p) >= 6 else None


def matches(instance, label):
    names = instance.get("categories", [])
    return label in names or instance.get("label") == label


def mask(instance):
    encoded = instance.get("mask")
    if encoded is None:
        return None
    if isinstance(encoded, np.ndarray):
        return encoded.astype(bool, copy=False)
    return decode_mask(encoded)


def rgbd_cloud(obs, ignored=(), stride=2):
    d = np.asarray(obs["depth"]["agentview"], dtype=float).squeeze()
    k = np.asarray(obs["camera_intrinsics"]["agentview"], dtype=float)
    t = np.asarray(obs["camera_extrinsics"]["agentview"], dtype=float)
    if d.ndim != 2 or k.shape!=(3,3) or t.shape!=(4,4) or min(k[0,0],k[1,1])<=0:
        raise ValueError("Expected calibrated fixed-camera metric depth")
    ok = np.isfinite(d) & (d > .02) & (d < 3.)
    for obj in ignored:
        m = mask(obj)
        if m is not None:
            if m.shape != d.shape:
                raise ValueError("Target mask and metric depth use different grids")
            ok &= ~m
    yy,xx = np.nonzero(ok[::stride,::stride])
    y,x=yy*stride,xx*stride; z=d[y,x]
    pc=np.column_stack([(x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z])
    return pc @ t[:3,:3].T+t[:3,3]


def table_height(scene_points, obj_points):
    anchor = np.median(obj_points, axis=0)
    r = np.linalg.norm(scene_points[:,:2] - anchor[:2],axis=1)
    low = np.quantile(obj_points[:,2],.04)
    p = scene_points[(r>.05)&(r<.24)&(scene_points[:,2] < low+.012)&(scene_points[:,2] > low-.13)]
    if len(p)<18:
        return None
    bins=np.floor(p[:,2]/.004).astype(int)
    v,n=np.unique(bins,return_counts=True)
    for i in np.argsort(-n):
        band=p[np.abs(p[:,2]-(v[i]+.5)*.004)<.004]
        if len(band)>=18 and np.min(np.ptp(band[:,:2],axis=0))>=.040:
            return float(np.median(band[:,2]))
    return None


@dataclass(frozen=True)
class Cylinder:
    xy: np.ndarray
    radius: float
    residual: float
    arc_radians: float
    uncertainty: float


def cylinder_fit(p):
    """Circle on upright side points. Reject flat faces, short arcs and ill-conditioned fits."""
    if len(p)<28:
        return None
    bottom,top=np.quantile(p[:,2],[.08,.92])
    if top-bottom<.018:
        return None
    xy=p[(p[:,2]>=bottom)&(p[:,2]<=top),:2]
    if len(xy)<22:return None
    origin=xy.mean(axis=0);xy=xy-origin
    rng=np.random.default_rng(137)
    best=None
    for _ in range(75):
        sample=xy[rng.choice(len(xy),3,replace=False)]
        a=2*(sample[1:]-sample[0]);b=np.sum(sample[1:]**2,axis=1)-sum(sample[0]**2)
        if abs(np.linalg.det(a))<1e-5:continue
        c=np.linalg.solve(a,b);r=np.linalg.norm(sample[0]-c)
        if not .009<r<.085:continue
        err=np.abs(np.linalg.norm(xy-c,axis=1)-r); keep=err<.003
        score=(int(keep.sum()), -float(np.median(err[keep])) if keep.any() else -1.)
        if best is None or score>best[0]:best=(score,keep)
    if best is None or best[0][0]<max(20,int(.55*len(xy))):return None
    sample=xy[best[1]]
    a=np.column_stack([2*sample,np.ones(len(sample))])
    x=np.linalg.lstsq(a,np.sum(sample**2,axis=1),rcond=None)[0]
    c=x[:2]; rad_sq=x[2]+c@c
    if rad_sq<=0:return None
    radius=float(np.sqrt(rad_sq)); d=sample-c
    residual=float(np.sqrt(np.mean((np.linalg.norm(d,axis=1)-radius)**2)))
    angles=np.sort(np.mod(np.arctan2(d[:,1],d[:,0]),2*np.pi))
    arc=float(2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
    uncertainty=max(.0015,residual)/max(.01,1.-np.cos(arc/2.))
    if arc<np.deg2rad(75) or uncertainty>.009 or residual>.0035 or not .009<radius<.085:
        return None
    return Cylinder(c+origin,radius,residual,arc,float(uncertainty))


def rim_options(p,eef):
    """Measured upper-rim patches, radial closure through just one wall."""
    if len(p)<18:return []
    high=np.quantile(p[:,2],.87)
    edge=p[p[:,2]>=high-.004]
    if len(edge)<8:return []
    lo,hi=np.quantile(p[:,:2],[.02,.98],axis=0);xy=(hi+lo)/2
    r=np.linalg.norm(edge[:,:2]-xy,axis=1)
    edge=edge[r>=np.quantile(r,.52)]
    chosen=[]
    for pt in edge[np.argsort(np.linalg.norm(edge[:,:2]-eef[:2],axis=1))]:
        if any(np.linalg.norm(pt[:2]-old[0][:2])<.016 for old in chosen):continue
        radial=pt[:2]-xy;radius=np.linalg.norm(radial)
        if radius<.018:continue
        radial/=radius
        patch=p[(np.linalg.norm(p[:,:2]-pt[:2],axis=1)<.015)&(p[:,2]>high-.017)]
        if len(patch)<3:continue
        thickness=np.ptp(patch[:,:2]@radial)
        if thickness>.022:continue
        contact=pt.copy();contact[2]-=.005
        chosen.append((contact,np.r_[radial,0.],float(thickness)))
        if len(chosen)>=8:break
    return chosen


def between(candidates,a,b):
    ca,cb=center(a),center(b)
    if ca is None or cb is None or a["id"]==b["id"]:return None
    axis=cb[:2]-ca[:2];length=np.linalg.norm(axis)
    if length<.025:return None
    axis/=length;rank=[]
    for obj in candidates:
        p=center(obj)
        if p is None or obj["id"] in (a["id"],b["id"]):continue
        d=p[:2]-ca[:2];along=d@axis
        if .05*length<along<.95*length:
            lateral=np.linalg.norm(d-along*axis)
            if lateral<=.5*length:rank.append((lateral,obj))
    rank.sort(key=lambda x:x[0])
    if not rank or len(rank)>1 and rank[1][0]-rank[0][0]<.006:return None
    return rank[0][1]


@dataclass(frozen=True)
class Drawer:
    handle: dict
    anchors: tuple
    reference: np.ndarray
    outward: np.ndarray
    bar: np.ndarray
    front_point: np.ndarray
    static_top: np.ndarray


def drawer_fragments(handles, fit):
    """Preserve raw IDs. A partly overlapping patch behind the fitted cabinet cannot be a protruding handle."""
    fitted = {fit.handle["id"], *fit.anchors}
    by_id = {obj["id"]: obj for obj in handles}
    excluded = {}
    for obj in handles:
        if obj["id"] in fitted:
            continue
        patch = mask(obj)
        cloud = points(obj)
        if patch is None or center(obj) is None or len(cloud) != patch.sum() or len(cloud)>96:
            continue
        for key in fit.anchors:
            other = by_id[key]
            main = mask(other)
            if main is None or main.shape!=patch.shape or abs(center(obj)[2]-center(other)[2])>.012:
                continue
            overlap = main[patch]
            if not .20<=overlap.mean()<1 or (~overlap).sum()<4:
                continue
            depth = (cloud-fit.front_point) @ fit.outward
            if np.max(depth) > 0 or np.max(depth[~overlap])>-.005 or np.quantile(depth,.9)>-.005:
                continue
            excluded[obj["id"]] = {"anchor":key,"surface_xyz":cloud.tolist(),
                                   "inside_anchor_mask":overlap.tolist()}
            break
    return excluded


def _visible_drawer_points(xyz,obs,robot_depth):
    """Keep points at an observed pixel of this fixed RGB-D frame and off the rendered Panda."""
    if not len(xyz):return xyz
    depth=np.asarray(obs["depth"]["agentview"]).squeeze()
    if robot_depth is None or robot_depth.shape!=depth.shape:return xyz[:0]
    cam=np.asarray(obs["camera_extrinsics"]["agentview"]);k=np.asarray(obs["camera_intrinsics"]["agentview"])
    pc=(xyz-cam[:3,3])@cam[:3,:3]
    front=(pc[:,2]>.02)&(pc[:,2]<3.)
    xyz,pc=xyz[front],pc[front]
    uv=pc[:,:2]/pc[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]
    ij=np.rint(uv).astype(int);u,v=ij.T
    valid=((u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
           &(np.max(np.abs(uv-ij),axis=1)<.002))
    xyz=xyz[valid];z=pc[valid,2];u,v=u[valid],v[valid]
    measured,robot=depth[v,u],robot_depth[v,u]
    # The self-depth renderer encodes background with its far-plane depth.
    try:
        from ..panda_self_depth import DEPTH_TOLERANCE_M
    except ImportError:
        from panda_self_depth import DEPTH_TOLERANCE_M
    return xyz[np.isfinite(robot)&(robot>.02)&(np.abs(measured-z)<=.001)
               &(np.abs(robot-z)>DEPTH_TOLERANCE_M)]


def drawer_reference_patches(items,obs,robot_depth):
    """Construct rest-frame templates only from RGB-D points the fixed camera actually saw off the robot."""
    return [dict(item,points=_visible_drawer_points(points(item),obs,robot_depth)) for item in items]


def registered_cabinet(cabinets,fit,obs,robot_depth,diagnostics):
    """Re-identify one cabinet by its fixed front above the upper handle, including after a mask ID change."""
    from scipy.spatial import cKDTree
    reference=fit.static_top
    diagnostics["top_reference_points"]=len(reference)
    if len(reference)<20 or np.ptp(reference@fit.bar)<.050:
        diagnostics["reason"]="insufficient stationary cabinet frontage above the original upper handle"
        return None
    # A large SAM mask is downsampled to a finite point cloud. A sparse nearest
    # neighbour can represent multiple real pixels on a thin strip of frontage.
    # Verify those individual original camera rays against measured depth before
    # crediting them. Pixels on the Panda or outside a candidate mask contribute zero.
    exact=_visible_drawer_points(reference,obs,robot_depth)
    camera=np.asarray(obs["camera_extrinsics"]["agentview"]);k=np.asarray(obs["camera_intrinsics"]["agentview"])
    cam=(exact-camera[:3,3])@camera[:3,:3]
    uv=np.rint(cam[:,:2]/cam[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
    pixels,indices=np.unique(uv,axis=0,return_index=True)
    exact=exact[indices]
    scores={};accepted=[];dense_counts={}
    for cabinet in cabinets:
        cloud=_visible_drawer_points(points(cabinet),obs,robot_depth)
        fraction=0.
        if len(cloud)>=18:
            near,indices=cKDTree(cloud).query(reference)
            keep=near<.005
            fraction=float(keep.mean())
            min_span=max(.050,.5*np.ptp(reference@fit.bar))
            sparse=(fraction>=.55 and len(np.unique(indices[keep]))>=18 and np.ptp(reference[keep]@fit.bar)>=min_span)
            topmask=mask(cabinet)
            support=exact[:0]
            if topmask is not None and topmask.shape==np.asarray(obs["depth"]["agentview"]).squeeze().shape:
                support=exact[topmask[pixels[:,1],pixels[:,0]]]
            dense_counts[cabinet["id"]]=len(support)
            dense_fraction=len(support)/len(reference)
            dense=(dense_fraction>=.55 and len(support)>=18 and np.ptp(support@fit.bar)>=min_span)
            if sparse or dense:
                accepted.append(cabinet)
            if not sparse and dense:fraction=max(fraction,dense_fraction)
        scores[cabinet["id"]]=fraction
    diagnostics["top_match_by_id"]=scores
    diagnostics["top_same_ray_pixels_by_id"]=dense_counts
    if len(accepted)!=1:
        diagnostics["reason"]="stationary top frontage absent or shared by multiple cabinet masks"
        return None
    selected=accepted[0]["id"]
    if any(scores[selected]-score<.15 for key,score in scores.items() if key!=selected):
        diagnostics["reason"]="runner-up cabinet has comparable stationary frontage"
        return None
    diagnostics["observed_cabinet_id"]=selected
    return accepted[0]


def registered_nested_drawer(handles,cabinets,original,fit,obs,robot_depth,check_next,diagnostics):
    """Resolve nested masks only for a verified, already moving drawer and a planned next pull."""
    cases=[];detail={};diagnostics["nested_candidates"]=detail
    def reject(reason):
        diagnostics["reason"]=reason
        return None
    count=len(fit.static_top)
    if count<20:return reject("missing original stationary frontage")
    exact_top=_visible_drawer_points(fit.static_top,obs,robot_depth)
    if len(exact_top)!=count:return reject("an original stationary-front ray is obscured or no longer supports the surface")
    camera=np.asarray(obs["camera_extrinsics"]["agentview"]);k=np.asarray(obs["camera_intrinsics"]["agentview"])
    pc=(exact_top-camera[:3,3])@camera[:3,:3]
    uv=np.unique(np.rint(pc[:,:2]/pc[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]).astype(int),axis=0)
    if len(uv)!=count:return reject("original stationary-front samples do not come from distinct pixels")
    shape=np.asarray(obs["depth"]["agentview"]).squeeze().shape
    for cabinet in cabinets:
        tid=cabinet["id"]
        if tid in detail:return reject("cabinet IDs are not unique in the current frame")
        patch=mask(cabinet)
        if patch is None or patch.shape!=shape:return reject("candidate mask unavailable on the current RGB-D grid")
        raw_count=int(patch[uv[:,1],uv[:,0]].sum())
        witness={};matched=registered_cabinet([cabinet],fit,obs,robot_depth,witness)
        exact=witness.get("top_same_ray_pixels_by_id",{}).get(tid,0)
        score=witness.get("top_match_by_id",{}).get(tid,0.)
        detail[tid]={"top_same_ray_pixels":raw_count,"top_match_fraction":score}
        # A missing/downsampled point cloud is not a measured zero. Exclude a rival
        # only if its actual segmented mask excludes every original frontage pixel.
        if score==0 and raw_count==0:continue
        # Each value counts DISTINCT original pixels, checked against the current RGB-D,
        # the candidate mask, and robot-only depth. Equality to the full original count
        # establishes the very same support in every mask; mere similar counts are weaker.
        if matched is None or exact!=count or raw_count!=count:
            return reject("an overlapping cabinet lacks the complete original non-robot frontage")
        row=registered_drawer(handles,cabinet,original,fit,obs,robot_depth,allow_lower_occlusion=True,
                              depth_middle=True,diagnostics=witness)
        if row is None:return reject("one nested cabinet has no independent full drawer registration")
        wall=_visible_drawer_points(points(cabinet),obs,robot_depth)
        wall=wall[abs((wall-fit.front_point)@fit.outward)<.004]
        if len(wall)<20:return reject("too few current front-plane points")
        normal=np.linalg.eigh(np.cov(wall.T))[1][:,0]
        if normal@fit.outward<0:normal=-normal
        if normal@fit.outward<np.cos(np.deg2rad(2.)):
            return reject("a current cabinet front disagrees with the original front orientation")
        detail[tid].update(area=int(patch.sum()),extension_m=float((row[0][1]["registered_center"]-fit.reference)@fit.outward),
                           upper_xyz=row[0][2]["registered_center"],front_offset_m=float((row[1]-fit.front_point)@fit.outward))
        cases.append((int(patch.sum()),tid,patch,row,normal))
    if len(cases)<2:return reject("fewer than two independently supported cabinet masks")
    cases.sort(key=lambda c:(c[0],c[1]))
    for left,right in zip(cases,cases[1:]):
        small,large=left[2],right[2]
        if small.shape!=large.shape or left[0]>=right[0] or np.any(small&~large):
            return reject("the supported cabinet masks are not strictly nested")
    if cases[0][0]/cases[-1][0]<.70:return reject("nested region overlap is too small")
    first=cases[0][3]
    for _,tid,_,row,normal in cases:
        if (normal@cases[0][4]<np.cos(np.deg2rad(2.)) or abs((row[1]-first[1])@fit.outward)>.001):
            return reject("registered fronts disagree between cabinet candidates")
        for a,b in zip(first[0],row[0]):
            if a is None or b is None:
                if a is not b:return reject("lower-anchor visibility differs between cabinet candidates")
                continue
            if (a["id"]!=b["id"] or np.linalg.norm(a["registered_center"]-b["registered_center"])>.001 or
                    not np.array_equal(a["mask"],b["mask"])):
                return reject("current registered handle or stationary anchor disagrees between cabinets")
        ik,clear=check_next(row[0][1])
        detail[tid].update(next_endpoint_ik=bool(ik),next_sweep_clear=bool(clear))
        if not ik or not clear:return reject("the next planned pull did not pass for every cabinet registration")
    diagnostics.update(reason="nested observations independently support the same attached drawer and next pull",
                       nested_iou=cases[0][0]/cases[-1][0],nested_shared_reference_pixels=count,
                       equivalent_cabinet_ids=[c[1] for c in cases],representative_mask_id=cases[0][1])
    return first


def drawer_pad_witness(obs,robot_depth,pose,pad,original,middle):
    """Inspect visible current surfaces between the fingers and immediately around the pads."""
    from scipy.spatial import cKDTree
    q=np.asarray(obs["gripper_qpos"]);half=abs(q[0]-q[1])/2-.0005
    cloud=rgbd_cloud(obs,stride=1);local=(cloud-pad)@pose[:3,:3]
    halo=(np.abs(local)<[.012,half+.003,.012]).all(axis=1)
    near=_visible_drawer_points(cloud[halo],obs,robot_depth)
    tight=(np.abs((near-pad)@pose[:3,:3])<[.008,half,.008]).all(axis=1)
    reference=points(original)+middle["registered_center"]-center(original)
    distances=cKDTree(reference).query(near)[0]
    proof={"witness_step":int(obs["step"]),"observed_gap_pixels":int(tight.sum()),"observed_pad_neighbourhood_pixels":len(near),
           "unexplained_pad_pixels":int((distances>.005).sum())}
    if np.any(distances>.005):
        return False,dict(proof,reason="a non-robot surface at the pads is inconsistent with the registered handle")
    if (np.count_nonzero(tight)<3 or len(near)<8 or np.linalg.norm(pad-middle["registered_center"])>.030):
        return False,dict(proof,reason="insufficient visible attached-handle surface at the measured finger gap")
    return True,dict(proof,reason="current finger-gap and neighbouring surfaces match the attached middle handle")


def registered_drawer(handles, cabinet, original, fit, obs, robot_depth, *, allow_lower_occlusion=False,
                      depth_middle=False, diagnostics=None):
    """Match fresh observed handle surfaces to three previously measured patches along a drawer axis."""
    from scipy.spatial import cKDTree
    info={} if diagnostics is None else diagnostics
    info["reason"]="insufficient current handle or front measurements"
    if not handles or not all(len(points(v)) for v in original):
        return None
    scene = np.unique(np.round(np.vstack([points(v) for v in handles]), 6), axis=0)
    wall = points(cabinet)
    if robot_depth is not None:
        scene = _visible_drawer_points(scene,obs,robot_depth)
        wall = _visible_drawer_points(wall,obs,robot_depth)
    wall = wall[abs((wall-fit.front_point) @ fit.outward)<.004]
    if len(wall)<20 or np.ptp(wall[:,2])<.05 or np.ptp(wall@fit.bar)<.05:
        return None
    cam = np.asarray(obs["camera_extrinsics"]["agentview"])
    k = np.asarray(obs["camera_intrinsics"]["agentview"])
    shape = np.asarray(obs["depth"]["agentview"]).squeeze().shape
    def pixel_coordinates(xyz):
        pc=(xyz-cam[:3,3])@cam[:3,:3]
        return np.rint(pc[:,:2]/pc[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
    result = []
    occlusion = None
    for idx, seed in enumerate(original):
        template = points(seed)
        c = center(seed)
        delta0 = template-c
        template=template[(abs(delta0[:,2])<.021)&(abs(delta0@fit.bar)<.075)
                          &(abs(delta0@fit.outward)<.032)]
        if len(template)<12:return None
        bar_bounds=np.quantile(template@fit.bar,[.05,.95])
        min_span=max(.018,.35*(bar_bounds[1]-bar_bounds[0]))
        pool=scene
        if depth_middle and idx==1:
            # Only the moving rail can use unsegmented depth. Never fill either reference
            # with the neighbouring cabinet, gripper pose, or an extrapolated anchor.
            pool=rgbd_cloud(obs,stride=1);delta=pool-c
            # Up to 200 mm of commanded extension, plus the original visible handle profile.
            sweep=((abs(delta[:,2])<.023)&(abs(delta@fit.bar)<.080)&
                   (delta@fit.outward>-.025)&(delta@fit.outward<.235))
            pool=_visible_drawer_points(pool[sweep],obs,robot_depth)
        if depth_middle and idx==2:
            upper=[obj for obj in handles if obj["id"]==seed["id"]]
            if len(upper)!=1:
                info["reason"]="the original fixed upper handle lacks a unique current mask"
                return None
            pool=_visible_drawer_points(points(upper[0]),obs,robot_depth)
        obs_pts = pool[(abs(pool[:,2]-c[2])<.023) & (abs((pool-c)@fit.bar)<.080)]
        info["reason"]="insufficient live surface for "+("lower anchor","moving middle handle","upper anchor")[idx]
        if len(obs_pts)<12:
            if idx==0 and allow_lower_occlusion:
                projected=pixel_coordinates(template)
                uv,at=np.unique(projected,axis=0,return_index=True)
                u,v=uv.T
                valid=(u>=0)&(u<shape[1])&(v>=0)&(v<shape[0])
                u,v=u[valid],v[valid]
                predicted=((template[at[valid]]-cam[:3,3])@cam[:3,:3])[:,2]
                d=np.asarray(obs["depth"]["agentview"]).squeeze()[v,u]
                good=np.isfinite(d)&(d>.02)&(d<3.)
                if good.sum()>=24 and good.sum()>=.9*len(d):
                    difference=predicted[good]-d[good]
                    if np.mean(difference>.006)>=.90 and np.mean(abs(difference)<=.001)<=.05:
                        sample=np.linspace(0,len(difference)-1,min(24,len(difference)),dtype=int)
                        occlusion={"step":int(obs["step"]),"lower_valid_pixels":int(good.sum()),
                            "lower_reference_and_observed_depth_m":np.column_stack((predicted[good][sample],d[good][sample])),
                            "nearer_fraction":float(np.mean(difference>.006)),
                            "static_front_sample_xyz":wall[np.linspace(0,len(wall)-1,min(32,len(wall)),dtype=int)],
                            "front_width_m":float(np.ptp(wall@fit.bar)),"front_height_m":float(np.ptp(wall[:,2]))}
                        result.append(None)
                        continue
            return None
        tree = cKDTree(obs_pts)
        old_pixels,now_pixels=pixel_coordinates(template),pixel_coordinates(obs_pts)
        fits = []
        shifts = np.arange(-.014,.214,.002) if idx==1 else [0.]
        for shift in shifts:
            distance, near = tree.query(template+shift*fit.outward, distance_upper_bound=.005)
            keep = np.isfinite(distance)
            pix = np.unique(near[keep])
            if len(pix)<12 or keep.sum()<max(12,.23*len(template)):
                continue
            visible = obs_pts[pix]
            if np.ptp(visible@fit.bar)<min_span:
                # A partly occluded stationary handle can still expose the very same
                # RGB-D pixels as the reference. Use that independent condition only at rest.
                close=np.flatnonzero(distance<.0008)
                same_ray=(old_pixels[close]==now_pixels[near[close]]).all(axis=1)
                identical=np.unique(near[close[same_ray]])
                if (abs(shift)>.0001 or len(identical)<18
                        or np.ptp(obs_pts[identical]@fit.bar)<.018):
                    continue
            delta = np.median(obs_pts[near[keep]]-template[keep],axis=0)
            if np.linalg.norm(delta-shift*fit.outward)>.007:
                continue
            quality = float(np.maximum(0., 1-distance[keep]/.005).sum())
            fits.append((quality, shift, c+delta, visible))
        if not fits:
            return None
        quality, shift, measured, visible = max(fits,key=lambda v:v[0])
        if any(abs(candidate-shift)>.014 and score>.75*quality for score,candidate,_,_ in fits):
            info["reason"]="two distinct translations match the same measured handle"
            return None
        if depth_middle and idx==1:
            # Independent of hand travel, a handle must retain its breadth, profile and
            # non-planar relief. A flat drawer front in the search tube is insufficient.
            delta=measured-c
            same=cKDTree(visible).query(template+delta)[0]<.005
            before=np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(template.T)),0.))
            after=np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(visible.T)),0.))
            info.update(middle_template_coverage=float(same.mean()),middle_visible_pixels=len(visible),
                        middle_profile_sigma_m=after.tolist(),middle_translation_m=float(delta@fit.outward))
            if (same.mean()<.50 or len(visible)<24 or np.ptp(visible@fit.bar)<max(.025,.50*np.ptp(template@fit.bar))
                    or after[0]<max(.0015,.45*before[0]) or after[1]<max(.003,.45*before[1])):
                info["reason"]="middle depth surface lacks the shape or coverage of the original handle"
                return None
        uv = pixel_coordinates(visible)
        mask_now = np.zeros(shape,dtype=bool)
        valid = (uv[:,0]>=0)&(uv[:,0]<shape[1])&(uv[:,1]>=0)&(uv[:,1]<shape[0])
        mask_now[uv[valid,1],uv[valid,0]] = True
        y,x=np.where(mask_now)
        if len(x)<12:return None
        box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        result.append(dict(seed,points=visible,mask=mask_now,bbox=box,center=measured,registered_center=measured,
                           source_camera="agentview",source_step=int(obs["step"])))
    if occlusion is not None:
        upper=result[2]
        if upper is None or np.linalg.norm(upper["registered_center"]-center(original[2]))>.012:
            return None
        upper_points=points(upper)
        if np.count_nonzero(upper["mask"])<18 or np.ptp(upper_points@fit.bar)<.018:
            return None
        occlusion["upper_visible_pixels"]=int(np.count_nonzero(upper["mask"]))
        occlusion["upper_span_m"]=float(np.ptp(upper_points@fit.bar))
        result[1]["lower_occlusion"]=occlusion
    info["reason"]="current cabinet and handle surfaces verified"
    return result, np.median(wall,axis=0)


def drawer_geometry(handles,cabinet):
    located = sorted(((center(h)[2], h) for h in handles if center(h) is not None), key=lambda pair: pair[0])
    if len({h["id"] for _, h in located}) != len(located):
        return None
    levels = []
    for z, h in located:
        if not levels or z - levels[-1][0][0] >= .018:
            levels.append([])
        levels[-1].append((z, h))
    if len(levels) != 3 or len(levels[1]) != 1:
        return None
    middle = levels[1][0][1]
    chosen = None
    for _, low in levels[0]:
        for _, high in levels[2]:
            fit = _fit_drawer_triplet([low, middle, high], cabinet)
            if fit is not None:
                # Two different supported references cannot give a unique motion check later.
                if chosen is not None:
                    return None
                chosen = fit
    return chosen


def _fit_drawer_triplet(handles,cabinet):
    centers=np.array([center(h) for h in handles])
    if np.min(np.diff(centers[:,2]))<.018:return None
    handle=handles[1];p=points(handle);wall=points(cabinet)
    if len(wall)<30 or len(p)<10:return None
    vals,dirs=np.linalg.eigh(np.cov(p[:,:2],rowvar=False))
    if vals[-1]<1.7*max(vals[0],1e-8):return None
    bar=np.r_[dirs[:,-1],0.]
    for h in (handles[0],handles[2]):
        hp=points(h)
        if len(hp)<10:return None
        vals,axes=np.linalg.eigh(np.cov(hp[:,:2],rowvar=False))
        if vals[-1]<1.7*max(vals[0],1e-8) or abs(axes[:,-1]@bar[:2])<.85:return None
    # A parallel front has a horizontal normal perpendicular to the bar.
    n0=np.array([-bar[1],bar[0],0.])
    deltas=wall-centers[1];width=max(.095,2.4*np.ptp(p@bar))
    use=(abs(deltas@bar)<width)&(wall[:,2]>centers[0,2]-.022)&(wall[:,2]<centers[2,2]+.025)
    for h in handles:
        ch=center(h);hp=points(h)
        use &= ~((abs((wall-ch)@bar)<np.ptp(hp@bar)*.55+.008)
                 &(abs(wall[:,2]-ch[2])<.014)&(abs((wall-ch)@n0)<.012))
    front=wall[use]
    if len(front)<20:return None
    rng=np.random.default_rng(246);best=None
    ordered=front[np.argsort(front@n0)]
    proposals=[(a,n0) for a in ordered[np.linspace(0,len(ordered)-1,45,dtype=int)]]
    for _ in range(90):
        a,b=front[rng.choice(len(front),2,replace=False)];d=b[:2]-a[:2];span=np.linalg.norm(d)
        if span<.035:continue
        n=np.array([-d[1]/span,d[0]/span,0.])
        if abs(n@bar)>.32:continue
        proposals.append((a,n))
    for a,n in proposals:
        hs=(centers-a)@n
        fixed=hs[[0,2]]
        if fixed.mean()<0:n=-n;hs=-hs;fixed=-fixed
        # A moving drawer front can itself be the densest plane. The upper and
        # lower fixed handles must both stand just in front of the chosen surface.
        if fixed.min()<.003 or fixed.max()>.085 or np.ptp(fixed)>.014:continue
        relative=centers[1]-(centers[0]+centers[2])/2
        if not -.012<=relative@n<=.212 or abs(relative@bar)>.035:continue
        keep=abs((front-a)@n)<.005;inliers=front[keep]
        if len(inliers)<18 or np.ptp(inliers[:,2])<.45*np.ptp(centers[:,2]) or np.ptp(inliers@bar)<.050:continue
        if min(np.sum(abs(inliers[:,2]-z)<.025) for z in centers[[0,2],2])<4:continue
        # A dense parallel back wall is behind the actual front. Compare surfaces
        # in depth bands wider than the fitted 5 mm plane thickness.
        score=(-int(np.mean(fixed)/.010),len(inliers),-np.ptp(fixed),-np.mean(fixed))
        if best is None or score>best[0]:best=(score,n,np.median(inliers,axis=0))
    if best is None:return None
    static_top=wall[(abs((wall-best[2])@best[1])<.004)&(wall[:,2]>centers[2,2]+.012)].copy()
    return Drawer(handle,(handles[0]["id"],handles[2]["id"]),(centers[0]+centers[2])/2,best[1],bar,best[2],static_top)


@dataclass(frozen=True)
class Container:
    hull: np.ndarray
    equations: np.ndarray
    support_z: float | None
    rim_z: float
    floor_equations: np.ndarray
    floor_xy: np.ndarray
    strict: bool = False
    obstructions_xy: np.ndarray | None = None

    def support_interval(self,xy):
        return None if self.support_z is None else (self.support_z,self.support_z)

    def margin(self,xy):
        xy=np.asarray(xy,dtype=float)
        return -np.max(xy@self.equations[:,:2].T + self.equations[:,2],axis=-1)

    def candidate_sites(self, footprint, occupied=()):
        counts = {"grid": 0, "edge": 0, "support": 0, "obstacle": 0, "occupied": 0, "feasible": 0}
        if self.support_z is None:
            return [], counts
        low=self.hull.min(axis=0); high=self.hull.max(axis=0)
        coords=np.stack(np.meshgrid(np.linspace(low[0],high[0],15),np.linspace(low[1],high[1],15)),-1).reshape(-1,2)
        feasible = []
        counts["grid"] = len(coords)
        for xy in coords:
            margin = float(self.margin(xy)) - footprint
            if margin < .003:
                counts["edge"] += 1
                continue
            if not self.supports(xy, footprint, check_obstacles=False):
                counts["support"] += 1
                continue
            if (self.strict and self.obstructions_xy is not None
                    and np.any(np.linalg.norm(self.obstructions_xy-xy,axis=1) < footprint+.003)):
                counts["obstacle"] += 1
                continue
            clearance = min((float(np.linalg.norm(xy-p))-other-footprint for p,other in occupied), default=np.inf)
            if clearance < .004:
                counts["occupied"] += 1
                continue
            feasible.append((xy,margin,clearance))
        counts["feasible"] = len(feasible)
        return feasible, counts

    def spot(self, footprint, occupied=(), reserve_slot=False):
        feasible, counts = self.candidate_sites(footprint, occupied)
        if not feasible:return None
        center0=self.hull.mean(axis=0)
        if reserve_slot and not occupied:
            # Reserve room for both measured-size footprints. A central first can may
            # allow a second mathematical circle while leaving no space for the fingers.
            sites=np.asarray([v[0] for v in feasible]);margins=np.asarray([v[1] for v in feasible])
            separation=np.linalg.norm(sites[:,None,:]-sites[None,:,:],axis=2)-2*footprint
            room=np.minimum(np.minimum(margins[:,None],margins[None,:]),separation/2)
            room[separation<.006]=-np.inf
            if not np.isfinite(room).any():return None
            first,_=np.unravel_index(np.argmax(room),room.shape)
            return sites[first]
        return max(feasible,key=lambda v:min(v[1],v[2])-.05*np.linalg.norm(v[0]-center0))[0]

    def supports(self, xy, radius, *, check_obstacles=True):
        if self.support_z is None:return False
        if self.strict:
            if self.margin(xy)<radius+.002 or len(self.floor_xy)<8:return False
            center=np.asarray(xy);angles=np.arange(12)*np.pi/6
            ring=np.column_stack((np.cos(angles),np.sin(angles)))
            samples=np.vstack((center,center+.45*radius*ring[::2],center+.85*radius*ring))
            near=self.floor_xy[np.linalg.norm(self.floor_xy-center,axis=1)<=radius+.014]
            if len(near)<12:return False
            tol=min(.010,max(.006,.28*radius))
            if np.max(np.min(np.linalg.norm(samples[:,None]-near,axis=2),axis=1))>tol:return False
            return not check_obstacles or self.obstructions_xy is None or not np.any(np.linalg.norm(self.obstructions_xy-center,axis=1)<radius+.003)
        # For a deep bin, a sliver of bottom on the far side cannot justify a
        # target over an unseen ledge. Require observed floor around this spot.
        if self.rim_z-self.support_z<=.040:return True
        delta=self.floor_xy-np.asarray(xy)
        margin=-np.max(np.asarray(xy)@self.floor_equations[:,:2].T+self.floor_equations[:,2])
        near=delta[np.linalg.norm(delta,axis=1)<=max(.032,1.6*radius)]
        return bool(margin>=radius and len(near)>=6 and all(np.any((near[:,0]*x>=0)&(near[:,1]*y>=0))
                     for x,y in ((1,1),(1,-1),(-1,1),(-1,-1))))


def basket_rim(instance):
    """Use the measured upper band; table pixels outside a side wall cannot enlarge the opening."""
    p=points(instance)
    if len(p)<32 or np.ptp(p[:,2])<.04:return None
    top=float(np.quantile(p[:,2],.94))
    rim=p[(p[:,2]>=top-.013)&(p[:,2]<=top+.010)]
    if len(rim)<24:return None
    xy=rim[:,:2];ctr=(np.quantile(xy,.98,axis=0)+np.quantile(xy,.02,axis=0))/2
    dist=np.linalg.norm(xy-ctr,axis=1)
    xy=xy[(dist>=.012)&(dist<=np.quantile(dist,.95)+.015)]
    if len(xy)<20:return None
    try:h=ConvexHull(xy)
    except QhullError:return None
    a=(np.arctan2(xy[:,1]-ctr[1],xy[:,0]-ctr[0])+2*np.pi)%(2*np.pi)
    if np.diff(np.r_[np.sort(a),np.min(a)+2*np.pi]).max()>np.pi/3:return None
    # A solid upper shelf can also have a convex hull. It cannot supply a free opening.
    inside=-(xy@h.equations[:,:2].T+h.equations[:,2]).max(axis=1)
    if np.mean(inside>.016)>.20:return None
    return xy[h.vertices],h.equations,top


def through_opening(xyz,camera,rim):
    polygon,eq,top=rim
    p=np.asarray(xyz);eye=np.asarray(camera)
    if not len(p) or eye[2]<=top+.008:return np.zeros(len(p),bool)
    below=((p[:,2]<=top-.008)&(p[:,2]>=top-.22)&
           np.all((p[:,:2]>=polygon.min(0))&(p[:,:2]<=polygon.max(0)),axis=1))
    if not below.any():return below
    idx=np.flatnonzero(below);p=p[idx]
    fraction=(top-eye[2])/np.minimum(p[:,2]-eye[2],-.00001)
    entry=eye[:2]+fraction[:,None]*(p[:,:2]-eye[:2])
    def margin(x):return -(x@eq[:,:2].T+eq[:,2]).max(axis=1)
    below[idx]=(margin(entry)>.004)&(margin(p[:,:2])>.005)
    return below


def measured_basket(instance,views,*,rim_override=None,footprint=None):
    """Fit a level support only to surfaces seen through the mouth and segmented as this basket."""
    rim = basket_rim(instance) if rim_override is None else rim_override
    if rim is None:return None
    hull,eq,top=rim;visible=[];material=[]
    for camera,all_xyz,basket_xyz in views:
        visible.append(all_xyz[through_opening(all_xyz,camera,rim)])
        material.append(basket_xyz[through_opening(basket_xyz,camera,rim)])
    observed=np.vstack(visible) if visible else np.empty((0,3))
    surface=np.vstack(material) if material else np.empty((0,3))
    empty=np.empty((0,2));unknown=Container(hull,eq,None,top,np.empty((0,3)),empty,True,empty)
    if len(surface)<16:return unknown
    # A horizontal band must occupy multiple independent XY cells away from the walls.
    depth=-(surface[:,:2]@eq[:,:2].T+eq[:,2]).max(axis=1)
    surface=surface[depth>.012]
    if len(surface)<16:return unknown
    wall=points(instance)
    wall_margin=-(wall[:,:2]@eq[:,:2].T+eq[:,2]).max(axis=1)
    wall=wall[(abs(wall_margin)<.015)&(wall[:,2]<top-.025)]
    if len(wall)<16:return unknown
    mid=(hull.min(0)+hull.max(0))/2
    sections=(wall[:,0]>mid[0]).astype(int)*2+(wall[:,1]>mid[1])
    feet=[np.quantile(wall[sections==j,2],.08) for j in range(4) if (sections==j).sum()>=8]
    if len(feet)<2:return unknown
    # Floor material should meet the lower sides of the observed basket. A separate high
    # shelf with a flat top must not be treated as an independently measured basin bottom.
    base=float(np.sort(feet)[1])
    best_small = None
    for level in np.unique(np.round(surface[:,2]/.003))*.003:
        band=surface[abs(surface[:,2]-level)<=.003]
        if len(band)<16:continue
        cells=np.unique(np.floor(band[:,:2]/.006).astype(int),axis=0)
        if len(cells)<12 or np.ptp(band[:,:2],axis=0).min()<.024:continue
        z=float(np.median(band[:,2]));floor=surface[abs(surface[:,2]-z)<=.004]
        if abs(z-base)>.020:continue
        # A sloped wall sliced at one height yields a line or narrow arc, not an interior floor.
        try:f=ConvexHull(floor[:,:2])
        except QhullError:continue
        if f.volume<.00045:continue
        high=observed[(observed[:,2]>z+.008)|(observed[:,2]<z-.008),:2]
        box=Container(hull,eq,z,top,f.equations,floor[:,:2],True,high)
        # Avoid favoring a lower wall band over a fully observed usable floor.
        if box.spot(.016) is not None:
            if footprint is None or box.spot(footprint) is not None:return box
            if best_small is None:best_small=box
    if best_small is not None and rim_override is not None and footprint is not None:
        from .local_support import local_basket
        return local_basket(best_small,views,rim,footprint,through_opening)
    return best_small if best_small is not None else unknown


def container_geometry(instance):
    p=points(instance)
    if len(p)<24:return None
    try:h=ConvexHull(p[:,:2])
    except QhullError:return None
    poly=p[h.vertices,:2];eq=h.equations
    inner=np.max(p[:,:2]@eq[:,:2].T+eq[:,2],axis=1)<-.006
    if np.sum(inner)<6:return None
    support=float(np.quantile(p[inner,2],.08));rim=float(np.quantile(p[:,2],.94))
    if rim<support-.002 or rim-support>.22:return None
    # A vertical wall may project into the 2-D hull. Require a genuinely spread
    # patch of visible support at the inferred height before lowering a held object.
    floor=p[inner & (abs(p[:,2]-support)<.008),:2]
    if len(floor)<6:return None
    try:floor_hull=ConvexHull(floor)
    except QhullError:return None
    if floor_hull.volume<max(.00010,.04*h.volume):return None
    return Container(poly,eq,support,max(rim,support),floor_hull.equations,floor)


def hand_volume(world,site,calibration,opening,inflation=.002):
    pad=calibration.pad_center(site)
    loc=(world-pad)@site[:3,:3];x,y,z=loc.T
    palm=(abs(x)<.033+inflation)&(abs(y)<.056+inflation)&(z>-.101-inflation)&(z<-.047+inflation)
    fingers=(abs(x)<.011+inflation)&(abs(abs(y)-(opening/2+.005))<.006+inflation)&(z>-.055-inflation)&(z<.012+inflation)
    return palm|fingers


def path_clear(p0,p1,obstacles,calibration,opening,*,payload=None,protected=None,inflation=.002):
    if not len(obstacles):return False
    delta=p1[:3,3]-p0[:3,3]
    spin=Rotation.from_matrix(p1[:3,:3]@p0[:3,:3].T).as_rotvec()
    n=max(2,int(np.ceil(max(np.linalg.norm(delta)/.012,np.linalg.norm(spin)/.16)))+1)
    low=np.minimum(p0[:3,3],p1[:3,3])-.18;high=np.maximum(p0[:3,3],p1[:3,3])+.18
    cloud=obstacles[np.all((obstacles>=low)&(obstacles<=high),axis=1)]
    # Self geometry at the current *observed* pose only. Other visible obstacles remain.
    initial_self=hand_volume(cloud,p0,calibration,opening,.003)
    cloud=cloud[~initial_self]
    if protected is not None:
        cloud=np.vstack((cloud,protected[np.all((protected>=low)&(protected<=high),axis=1)]))
    if not len(cloud):return True
    for alpha in np.linspace(0,1,n)[1:]:
        pose=np.eye(4);pose[:3,3]=p0[:3,3]+alpha*delta
        pose[:3,:3]=Rotation.from_rotvec(alpha*spin).as_matrix()@p0[:3,:3]
        if hand_volume(cloud,pose,calibration,opening,inflation).any():return False
        if payload:
            offset,radius,below,above=payload;p=pose[:3,3]
            hit=(np.linalg.norm(cloud[:,:2]-p[:2]-offset,axis=1)<radius)&(cloud[:,2]>p[2]-below)&(cloud[:,2]<p[2]+above)
            if hasattr(payload,"occupied"):hit=payload.occupied(cloud,pose,p0,p1,hit)
            if hit.any():return False
    return True


def wrist_confirmation(scene,obs,query,depth_window=(-.035,.035)):
    """Image-space gap between two detected fingers, with local metric depth agreement."""
    fingers=[v for v in scene.get("instances",[]) if matches(v,"gripper finger") and mask(v) is not None]
    if len(fingers)!=2:return None
    labels=scene.get("labels",{}); decision=labels.get(query,{})
    target_id=decision.get("id")
    values=[v for v in scene.get("instances",[]) if matches(v,query) or v["id"]==target_id]
    if query in ("alphabet soup","tomato sauce") and target_id is None:return None
    if target_id is not None:values=[v for v in values if v["id"]==target_id]
    if not values:return None
    depth=obs.get("depth",{}).get("wrist")
    if depth is None:return None
    depth=np.asarray(depth).squeeze()
    masks=[mask(f) for f in fingers]
    if any(m.shape!=depth.shape or m.sum()<5 for m in masks):return None
    pts=[np.column_stack(np.nonzero(m))[:,::-1] for m in masks]
    ca,cb=[np.median(p,axis=0) for p in pts];ax=cb-ca;span=np.linalg.norm(ax)
    if span<5:return None
    ax=ax/span;perp=np.array([-ax[1],ax[0]])
    h,w=depth.shape;yy,xx=np.indices((h,w));u=xx*ax[0]+yy*ax[1];v=xx*perp[0]+yy*perp[1]
    gap=np.zeros_like(depth,dtype=bool)
    # At each cross-section use opposing finger edges, not the centre of the whole wrist image.
    vlo=max(np.quantile(p@perp,.06) for p in pts);vhi=min(np.quantile(p@perp,.94) for p in pts)
    for level in np.arange(vlo,vhi,2.):
        aa=pts[0][abs(pts[0]@perp-level)<=2.];bb=pts[1][abs(pts[1]@perp-level)<=2.]
        if not len(aa) or not len(bb):continue
        l=np.quantile(aa@ax,.90);r=np.quantile(bb@ax,.10)
        if r-l<1 or r-l>.65*w:continue
        gap|=(abs(v-level)<=1.2)&(u>=l-.5)&(u<=r+.5)
    if gap.sum()<5:return None
    finger_depth=[]
    for m in masks:
        d=depth[m & np.isfinite(depth) & (depth>0)]
        if len(d)<4:return None
        finger_depth.append(np.median(d))
    avg=float(np.mean(finger_depth))
    valid=gap & np.isfinite(depth) & (depth>0) & (depth-avg>=depth_window[0]) & (depth-avg<=depth_window[1])
    results=[]
    for obj in values:
        m=mask(obj)
        if m is None or m.shape!=depth.shape:return None
        results.append(np.count_nonzero(m&valid)>=max(4,min(16,int(.06*gap.sum()))))
    if sum(results)>1:return None
    return bool(sum(results)==1)

