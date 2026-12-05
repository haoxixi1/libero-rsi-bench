"""Frozen closed-loop manipulation for the team's public RGB-D and macro_target_eef API."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass,field
import re

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt

if __package__:
    from .package_evidence import joined_package_words
    from .placement_v3 import PlacementSkills
    from .surface_tracking import bowl_fragment, stationary_fragment
    from .inspection_geometry import partial_label_view, partial_text_coverage, observed_azimuth_step, wrist_on_basket
    from .contracts import GripperCalibration, PandaIK, measured_pose, rigid, rotation_error
    from .panda_self_depth import public_panda_surface, self_matches, wrist_pad_observation
    from .providers.grasp import GraspClient
    from .providers import grasp_geometry as geometry
else:
    from package_evidence import joined_package_words
    from placement_v3 import PlacementSkills
    from surface_tracking import bowl_fragment, stationary_fragment
    from inspection_geometry import partial_label_view, partial_text_coverage, observed_azimuth_step, wrist_on_basket
    from contracts import GripperCalibration, PandaIK, measured_pose, rigid, rotation_error
    from panda_self_depth import public_panda_surface, self_matches, wrist_pad_observation
    from providers.grasp import GraspClient
    from providers import grasp_geometry as geometry

between_objects = geometry.between
center, container_geometry, cylinder_fit = geometry.center, geometry.container_geometry, geometry.cylinder_fit
drawer_geometry, hand_volume, matches = geometry.drawer_geometry, geometry.hand_volume, geometry.matches
path_clear, points, rgbd_cloud = geometry.path_clear, geometry.points, geometry.rgbd_cloud
rim_options, table_height, wrist_confirmation = geometry.rim_options, geometry.table_height, geometry.wrist_confirmation


PACKAGES = ("alphabet soup", "tomato sauce")
BASIC = {
    "spatial": ("black bowl", "bowl", "plate", "ramekin"),
    "object": ("can", "carton", "alphabet soup", "basket"),
    "goal": ("drawer handle", "cabinet", "drawer front"),
    "long": ("can", "carton", "alphabet soup", "tomato sauce", "basket"),
}
POS_TOL, ROT_TOL = .012, .08
# In robosuite 1.4.1 panda/robot.xml the eye_in_hand camera on right_hand
# has pos=[.05,0,0], quat(wxyz)=[0,.707108,.707108,0]. Its OpenGL -Z
# optical axis is hand +Z. panda_gripper.xml puts grip_site at hand Z=.097.
EYE_FROM_SITE = np.array([.05, 0., -.097])


def package_fragment_turn(query, reading):
    """A clipped word can guide a new camera pose. It never establishes a product identity."""
    if (query not in PACKAGES or reading.get("product") is not None or
            reading.get("model_category") not in (None,"unknown",query) or reading.get("reason")=="contradictory_readings"):
        return None
    distinctive=query.split()[0]
    sources=[str(reading.get("visible_words",""))]+[str(line.get("text","")) for line in reading.get("ocr",[])
                                                     if line.get("score",0)>=.75]
    fragments={}
    for token in re.findall(r"[a-z]+"," ".join(sources).lower()):
        if 4<=len(token)<len(distinctive):
            if distinctive.startswith(token):
                fragments[token]=20.
            elif distinctive.endswith(token):
                fragments[token]=-20.
    if not fragments or len(set(fragments.values()))!=1:
        return None
    token=max(fragments,key=len)
    return token,fragments[token]


def side_view_pose(obj, horizontal, calibration, current_rotation, tilt_deg=38., distance=.245):
    """Aim the wrist camera at a visible package with minimal rotation from its measured attitude."""
    target = position(obj).copy()
    cylinder = cylinder_fit(points(obj))
    if cylinder is not None:
        target[:2] = cylinder.xy
    direction = np.asarray(horizontal, dtype=float) / np.linalg.norm(horizontal)
    tilt = np.deg2rad(tilt_deg)
    z = np.r_[-np.sin(tilt)*direction, -np.cos(tilt)]
    eye = target - distance*z
    old_z = current_rotation[:, 2]
    axis = np.cross(old_z, z)
    sine, cosine = np.linalg.norm(axis), np.clip(old_z @ z, -1., 1.)
    if sine > 1e-8:
        swing = Rotation.from_rotvec(axis * (np.arctan2(sine, cosine) / sine))
    else:
        swing = Rotation.from_rotvec(current_rotation[:, 0] * (np.pi if cosine < 0 else 0.))
    rotation = swing.as_matrix() @ current_rotation
    if distance < .20 and rotation[2,0] > 0.:
        # Keep the camera's lateral mounting offset from pushing the gripper below the lens.
        x=np.cross([0.,0.,1.],z)
        x/=np.linalg.norm(x)
        if np.dot(x,rotation[:,0])<0:
            x=-x
        rotation=np.column_stack((x,np.cross(z,x),z))
    goal = np.eye(4)
    goal[:3, :3] = rotation
    offset = EYE_FROM_SITE.copy()
    offset[2] = -calibration.site_z_m
    goal[:3, 3] = eye - rotation @ offset
    return goal


def fits_wrist_mask(obj, wrist_item, obs, calibration):
    """Check a fixed-view surface against independent depth at the same wrist pixels."""
    k = obs.get("camera_intrinsics", {}).get("robot0_eye_in_hand")
    if k is None:
        k = obs.get("camera_intrinsics", {}).get("wrist")
    depth = obs.get("depth", {}).get("wrist")
    mask = geometry.mask(wrist_item)
    if k is None or depth is None or mask is None or mask.sum() < 8:
        return None
    k, depth = np.asarray(k), np.asarray(depth).squeeze()
    if k.shape != (3, 3) or depth.shape != mask.shape or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:
        return None
    pose = measured_pose(obs)
    offset = EYE_FROM_SITE.copy()
    offset[2] = -calibration.site_z_m
    eye = pose[:3, 3] + pose[:3, :3] @ offset
    surface = points(obj)
    if len(surface) < 24:
        return None
    hand = (surface - eye) @ pose[:3, :3]
    hand = hand[(hand[:,2] > .055) & (hand[:,2] < .5)]
    if not len(hand):
        return False
    # The public camera's (right, down, forward) axes are (-hand Y, -hand X, +hand Z).
    x = np.rint(k[0,2] - k[0,0]*hand[:,1]/hand[:,2]).astype(int)
    y = np.rint(k[1,2] - k[1,1]*hand[:,0]/hand[:,2]).astype(int)
    h,w = mask.shape
    inside = (x>=0) & (x<w) & (y>=0) & (y<h)
    x,y,z = x[inside],y[inside],hand[inside,2]
    if not len(x) or not mask[y,x].any():
        return False
    measured = depth[y,x]
    valid = np.isfinite(measured) & (measured>.02)
    # Missing depth is inconclusive. A handful of valid rays on the fringe of a
    # different package can still exclude it when the measured surface is elsewhere.
    if np.any(~valid & mask[y,x]) and np.count_nonzero(valid & mask[y,x]) < 6:
        return None
    consistent = valid & (np.abs(measured-z)<=.010)
    pixels = np.unique(y[consistent]*w+x[consistent])
    support = pixels[mask.ravel()[pixels]]
    if (not len(support) or len(support)<.12*len(pixels) or
            (len(pixels)>=24 and len(support)<8 and len(support)<.25*len(pixels))):
        return False
    if len(support)<24 or len(support)<.70*len(pixels):
        return None
    coverage = np.column_stack((support%w, support//w))
    if min(np.ptp(coverage,axis=0))<6 or np.linalg.eigvalsh(np.cov(coverage.T))[0]<3.:
        return None
    return True


def serial(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,(list,tuple)): return [serial(v) for v in value]
    if isinstance(value,dict): return {k:serial(v) for k,v in value.items()}
    return value


def opening(obs):
    q = np.asarray(obs["gripper_qpos"], dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError("Two public finger joint positions are required")
    return float(abs(q[0]-q[1]))


def approach_drift(before, after, kind):
    """Stability of a cylinder's measured axis and visible top, or of a generic target's centre."""
    if kind == "can":
        subset=stationary_fragment(points(before),points(after),partial=True)
        if subset is not None:return subset["p90_m"]
        a, b = [cylinder_fit(points(obj)) for obj in (before, after)]
        if a is not None and b is not None:
            if abs(a.radius-b.radius) > a.uncertainty+b.uncertainty+.002:
                return np.inf
            top = [np.quantile(points(obj)[:,2], .90) for obj in (before, after)]
            return float(np.linalg.norm(np.r_[b.xy-a.xy, top[1]-top[0]]))
    return float(np.linalg.norm(position(after)-position(before)))


def same_edge_silhouette(target, other, m, om, protected_ids):
    overlap = np.sum(om & m)
    return (other["id"] not in protected_ids and np.max(np.abs(np.asarray(other["bbox"])-target["bbox"])) <= 2
            and overlap >= .95*min(om.sum(),m.sum()))


def carry_reference(obs,target,support):
    """Retain the measured source mask, depth and fixed-camera calibration for the first lift."""
    return {"id":target["id"],"center":position(target).copy(),"support":support,
            "mask":geometry.mask(target).copy(),"depth":np.asarray(obs["depth"]["agentview"]).squeeze().copy(),
            "camera":np.asarray(obs["camera_extrinsics"]["agentview"]).copy(),
            "intrinsics":np.asarray(obs["camera_intrinsics"]["agentview"]).copy()}


def lift_target_mask(obs, target, scene, support_z, prior=None, protected_ids=()):
    """Identify narrow target-edge depth samples; a carried silhouette can supply a second observation."""
    m = geometry.mask(target)
    if m is None or not m.any() or not np.isfinite(support_z):
        return m
    depth = np.asarray(obs["depth"]["agentview"], dtype=float).squeeze()
    k = np.asarray(obs["camera_intrinsics"]["agentview"])
    t = np.asarray(obs["camera_extrinsics"]["agentview"])
    valid = np.isfinite(depth) & (depth > .02) & (depth < 3.)
    inside = m & valid
    if not inside.any():
        return m
    distance, nearest = distance_transform_edt(~inside, return_indices=True)
    edge = ~m & valid & (distance <= (4. if prior is not None else 2.)) & (abs(depth-depth[tuple(nearest)]) <= .015)
    foreign = np.zeros_like(m)
    alias = np.zeros_like(m)
    for other in scene:
        om = geometry.mask(other)
        if other["id"] == target["id"] or om is None or not om.any():
            continue
        same_silhouette = same_edge_silhouette(target,other,m,om,protected_ids)
        if same_silhouette:
            alias |= om
        else:
            foreign |= om
    if foreign.any():
        edge &= distance_transform_edt(~foreign) > 2.
    y, x = np.nonzero(edge)
    if not len(y):
        return m
    z = depth[y, x]
    rays = np.column_stack(((x-k[0,2])*z/k[0,0], (y-k[1,2])*z/k[1,1], z))
    world = rays @ t[:3,:3].T+t[:3,3]
    above_support = world[:,2] > support_z + .010
    independent = np.zeros(len(y),dtype=bool)
    if prior is not None:
        # Transport the point back to the previous measured object position. Confirm its
        # source mask and depth at that pixel, and that the current ray changed with motion.
        displacement = position(target)-prior["center"]
        old_t,old_k = prior["camera"],prior["intrinsics"]
        if .012 <= np.linalg.norm(displacement) <= .18 and np.allclose(t,old_t,atol=1e-6) and np.allclose(k,old_k):
            pc = (world-displacement-old_t[:3,3]) @ old_t[:3,:3]
            uv = np.rint(pc[:,:2]/pc[:,2,None]*[old_k[0,0],old_k[1,1]]+old_k[:2,2]).astype(int)
            u,v = uv.T
            visible=(pc[:,2]>.02)&(u>=0)&(v>=0)&(u<m.shape[1])&(v<m.shape[0])
            olddepth=prior["depth"]
            source=prior["mask"][v[visible],u[visible]].copy()
            independent[visible]=(source &
                (abs(olddepth[v[visible],u[visible]]-pc[visible,2])<=.006) &
                (abs(olddepth[y[visible],x[visible]]-z[visible])>=.004))
    ordinary=(distance[y,x]<=2.)&~alias[y,x]
    # A single coincident depth value on the other side of an occluding edge is insufficient.
    supporters = np.zeros(len(y), dtype=int)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if dx*dx+dy*dy > 25:
                continue
            iy, ix = y+dy, x+dx
            available = (iy >= 0) & (iy < m.shape[0]) & (ix >= 0) & (ix < m.shape[1])
            a, b = iy[available], ix[available]
            within=(dx*dx+dy*dy<=10) | independent[available]
            supporters[available] += within & inside[a,b] & (np.abs(depth[a,b]-z[available]) <= .010)
    accepted = above_support & (supporters >= 3) & (ordinary | independent)
    expanded = m.copy()
    expanded[y[accepted], x[accepted]] = True
    return expanded


def wrist_surface_resolved(count, spread, total, *, exclusive, closed_can):
    if min(spread) >= 2:
        return True
    # A narrow arc can be visible on a closed cylinder. The second camera must
    # still verify its identity and depth independently in _check_wrist.
    return bool(closed_can and exclusive and min(spread) >= 1 and max(spread) >= 16
                and count >= 20 and total > 0 and count >= .80*total)


def translated(pose, shift):
    pose = pose.copy()
    pose[:3,3] += shift
    return pose


def residual(goal, obs):
    observed = measured_pose(obs)
    pos = float(np.linalg.norm(goal[:3,3] - observed[:3,3]))
    rot = float(np.linalg.norm(rotation_error(goal[:3,:3], observed[:3,:3])))
    return pos, rot


def position(obj):
    p = points(obj)
    if len(p) < 10: return None
    lo, hi = np.quantile(p,[.03,.97],axis=0)
    return (lo + hi)/2


def footprint(obj):
    p = points(obj); c = position(obj)
    if c is None: return None
    return float(np.quantile(np.linalg.norm(p[:,:2]-c[:2],axis=1), .97) + .002)


@dataclass
class Held:
    track_id: str
    query: str
    kind: str
    offset: np.ndarray
    radius: float
    below: tuple
    above: float
    contact_opening: float
    reference_rotation: np.ndarray | None = None

    def offset_at(self,rotation):
        return self.offset if self.reference_rotation is None else rotation@self.reference_rotation.T@self.offset


@dataclass
class PendingGrip:
    """A close command has been sent. The jaws may contain something."""
    track_id: str
    query: str
    contact_pose: np.ndarray
    source_xyz: np.ndarray
    support_z: float | None = None
    cabinet_id: str | None = None
    drawer: object = None
    anchors: tuple = ()
    measured_drawer_pulls: int = 0


@dataclass
class Placement:
    container_id: str
    radius: float
    release_object: np.ndarray
    release_eef: np.ndarray
    release_step: int
    samples: list = field(default_factory=list)

    def observe_support(self,obj,box,step):
        p=position(obj);bottom=float(np.quantile(points(obj)[:,2],.025))
        heights=box.support_interval(p[:2])
        support_z=heights[1] if heights is not None else None
        row={"step":step,"xyz":p,"bottom_interval":[bottom-.008,bottom+.004],"support_z":support_z,
             "margin":float(box.margin(p[:2])),"boundary":float(np.quantile(box.margin(points(obj)[:,:2]),.03)),
             "local_floor":box.supports(p[:2],self.radius)}
        lo,hi=row["bottom_interval"]
        resting=(row["margin"]>=self.radius+.001 and row["boundary"]>=-.001 and row["local_floor"]
                 and heights is not None and support_z-.015<=lo<=hi<=support_z+.025)
        if not resting:self.samples.clear()
        elif not self.samples or self.samples[-1]["step"]!=step:
            self.samples=(self.samples+[row])[-2:]
        return row


def carried_measurement(before, after, eef_before, eef_after, support_z, wrists, contact, jaw, *, rim_motion=False):
    """Estimate hanging height after observed contact and matching measured translations."""
    p, q = position(before), position(after)
    if (not contact or (not rim_motion and (len(wrists)!=2 or any(v is not True for v in wrists))) or p is None
            or q is None or support_z is None or not .0015 < jaw < .079):
        return None
    hand_move = eef_after-eef_before; obj_move = q-p
    if min(hand_move[2],obj_move[2]) < .015 or np.linalg.norm(hand_move-obj_move) > .025:
        return None
    initial_edge = float(np.quantile(points(before)[:,2],.03))
    raised_edge = float(np.quantile(points(after)[:,2],.03))
    if not -.008 <= initial_edge-support_z <= .025:
        return None
    expected = support_z + obj_move[2]
    observed = raised_edge - (initial_edge - support_z)
    if abs(observed-expected) > .016:
        return None
    lower = float(eef_after[2] - max(expected,observed) - .006)
    upper = float(eef_after[2] - min(expected,observed) + .006)
    if not -.018 <= lower <= upper <= .16:
        return None
    return (lower,upper)


def release_gate(held, obj, box, goal, obs):
    if held is None or obj is None or box is None or box.support_z is None:
        return False, None
    cur=position(obj)
    if cur is None: return False, None
    eef=np.asarray(obs["eef_pos"]); err, angle=residual(goal,obs)
    lower,upper=held.below
    heights=box.support_interval(cur[:2])
    if heights is None:return False,None
    gap=(float(eef[2]-upper-heights[1]),float(eef[2]-lower-heights[0]))
    predicted=eef+held.offset_at(measured_pose(obs)[:3,:3])
    followed=np.linalg.norm(cur-predicted)<=.023
    current=points(obj)
    visible_inside=np.quantile(box.margin(current[:,:2]),.03)>=.001
    inside=box.margin(cur[:2]) >= held.radius+.002 and visible_inside and box.supports(cur[:2],held.radius)
    jaw=opening(obs)
    still_grasping=.0015 < jaw < .079 and abs(jaw-held.contact_opening)<.016
    return bool(err<=POS_TOL and angle<=ROT_TOL and inside and followed and still_grasping
                and -.008<=gap[0]<=gap[1]<=.04), gap


class Skills(PlacementSkills):
    def __init__(self, api, meta, task, vision, grasps=None, observer=None, ik=None):
        self.api,self.meta,self.task,self.vision=api,meta,task,vision
        self.grasps=grasps if grasps is not None else GraspClient()
        self.observer,self.ik=observer,ik
        self.cal=GripperCalibration()
        self.turns=0
        self.max_turns=min(25 if task=="long" else 15,int(meta.get("max_macro_turns",25 if task=="long" else 15)))
        self.cache={}
        self.names={}
        self.ids={}
        self.expected={}
        self.package_sightings={}
        self.partial_views={}
        self.reading_poses={}
        self.placed={}
        self.looked=set()
        self.ruled_out=set()
        self.held=None
        self.hold_verified=False
        self.pending=None
        self.release_pending=None
        self.drawer_reference=None
        self.drawer_template=None
        self.grip=-1
        self.checks=(None,None)
        self.self_depth_cache=None
        self.carry_surface_reference=None
        self.plan_stats={}

    @property
    def obs(self):
        return self.api.get_obs()

    def holding(self, track_id=None):
        return bool(self.held is not None and self.hold_verified and self.pending is None and not self.release_pending
                    and (track_id is None or self.held.track_id==track_id))

    def _event(self, kind, query="", track_id=None, **fields):
        if self.observer is not None:
            self.observer(serial(dict(kind=kind,step=int(self.obs["step"]),query=query,track_id=track_id,**fields)))

    def _gap(self,query,reason,stage,tid=None,candidates=(),evidence=None):
        self._event("observation_gap",query,tid,expected_stage=stage,reason=reason,evidence=evidence,
                    candidate_ids=[v["id"] for v in candidates],
                    boxes=[{k:v.get(k) for k in ("id","bbox","score","source_camera","source_step")} for v in candidates])
        return False

    def _scene(self, view="agentview", queries=None):
        if queries is None:
            if view != "agentview":
                raise ValueError("Pass explicit wrist geometry or inspection terms")
            queries=tuple(q for q in BASIC[self.task] if q not in PACKAGES)
        queries=tuple(queries)
        obs=self.obs; key=(int(obs["step"]),view,queries)
        if key not in self.cache:
            try:
                result = self.vision.analyze(obs,list(queries),view=view)
            except Exception as exc:
                self._event("provider_error",provider="vision",message=str(exc))
                raise
            if not isinstance(result,dict) or not isinstance(result.get("instances"),list):
                raise ValueError("Vision result must include a list of observed instances")
            result=dict(result,instances=[dict(v,source_camera=view,source_step=key[0]) for v in result["instances"]])
            boxes=[{k:v.get(k) for k in ("id","label","bbox","score","source_camera","source_step")}
                   for v in sorted(result["instances"],key=lambda o:-float(o.get("score",0)))[:8]
                   if v.get("bbox") is not None]
            self._event("camera_candidates",source_camera=view,source_step=key[0],boxes=boxes)
            if view=="agentview" and "can" in queries and "carton" in queries:
                self._check_package_sightings(result)
                for hint_key,hint in list(self.reading_poses.items()):
                    tid,product=hint_key
                    candidate=next((v for v in result["instances"] if v["id"]==tid),None)
                    xyz=position(candidate) if candidate is not None else None
                    if (xyz is None or candidate.get("continuous") is not True
                            or np.linalg.norm(xyz-hint["center"])>=.020
                            or (candidate.get("identity") or {}).get("product") not in (None,product)
                            or self.names.get(tid) not in (None,product)):
                        del self.reading_poses[hint_key]
                for (tid,product),prior in list(self.partial_views.items()):
                    obj=next((v for v in result["instances"] if v["id"]==tid),None)
                    xyz=position(obj) if obj is not None else None
                    if (xyz is None or obj.get("continuous") is not True or
                            (obj.get("identity") or {}).get("product") not in (None,product) or
                            any(v["id"]!=tid and (v.get("identity") or {}).get("product")==product for v in result["instances"]) or
                            any(np.linalg.norm(xyz-v["fixed_center"])>=.020 for v in prior)):
                        del self.partial_views[(tid,product)]
            for usage in result.get("model_usage", []):
                self._event("vision_usage", view=view, **usage)
                counter=getattr(self.api,"record_llm_cost",None)
                if counter is not None:
                    actual={k:usage[k] for k in ("prompt_tokens","completion_tokens") if isinstance(usage.get(k),int)}
                    counter(unique_calls=1,total_calls=1,**actual)
            # Keep at most the two views of this observation. No stale masks enter the next move.
            self.cache={k:v for k,v in self.cache.items() if k[0]==key[0]}
            self.cache[key]=result
        return self.cache[key]

    def _instances(self, scene, query):
        if query == "ramekin" and query in scene.get("labels", {}):
            ref = scene["labels"][query].get("id")
            return [v for v in scene["instances"] if v["id"] == ref]
        if query in PACKAGES:
            target=scene.get("labels",{}).get(query,{}).get("id")
            return [v for v in scene["instances"] if matches(v,"can") or matches(v,"carton")
                    or matches(v,query) or v["id"]==target]
        return [v for v in scene["instances"] if matches(v,query)]

    def candidates(self, query):
        allowed={"black bowl","plate","ramekin","basket","alphabet soup","tomato sauce",
                 "drawer handle","middle drawer handle","cabinet","can","carton"}
        if query not in allowed:
            return []
        observed_query="drawer handle" if query=="middle drawer handle" else query
        scene=self._scene(queries=BASIC[self.task]) if query in PACKAGES else self._scene()
        candidates=self._instances(scene,observed_query)
        labels=scene.get("labels",{}).get(query,{})
        readings=(labels.get("evidence") or {}).get("readings",{})
        output=[]
        for obj in sorted(candidates,key=lambda v:-float(v.get("score",0))):
            ident=obj["id"];xyz=position(obj)
            reading=obj.get("identity") or readings.get(ident) or {}
            source=obj.get("source_camera","agentview")
            box=obj.get("bbox")
            row={"id":ident,"label":obj.get("label"),"query":query,"score":obj.get("score"),
                 "camera":source,"source_step":obj.get("source_step",self.obs["step"]),"bbox":box,
                 "center_xyz_m":None if xyz is None else xyz.tolist(),"model_category":reading.get("model_category"),
                 "visible_words":reading.get("visible_words"),"ocr":reading.get("ocr",[])[:4],
                 "confirmed_product":self.names.get(ident) if self.names.get(ident) in PACKAGES else reading.get("product")}
            output.append(row)
            if len(output)==5:break
        return serial(output)

    def _remember(self, query, obj, ids, method, evidence):
        tid=obj["id"]
        if query in PACKAGES and any(k!=tid and self.names.get(k)==query for k in self.names):
            return None
        if tid in self.names and self.names[tid] != query: return None
        self.names[tid]=query
        self.ids[tid]=tid
        self.expected[tid]=position(obj)
        geometric_center=center(obj) if query in ("black bowl","middle drawer handle") else position(obj)
        self._event("identity",query,tid,method=method,evidence=evidence,bbox=obj.get("bbox"),
                    source_camera=obj.get("source_camera"),source_step=obj.get("source_step"),
                    center_xyz=geometric_center,candidate_ids=list(dict.fromkeys(ids)))
        return tid

    def _check_package_sightings(self, scene):
        """Invalidate a wrist observation if a later fixed frame loses or contradicts its track."""
        for product,sighting in list(self.package_sightings.items()):
            tid=sighting["fixed_id"]
            obj=next((v for v in scene["instances"] if v["id"]==tid),None)
            xyz=position(obj) if obj is not None else None
            confirmed=[v for v in scene["instances"] if (v.get("identity") or {}).get("product")==product]
            labels=scene.get("labels",{})
            conflict=any(d.get("status")=="accepted" and (
                (q==product and d.get("id")!=tid) or (q!=product and d.get("id")==tid))
                for q,d in labels.items() if q in PACKAGES)
            if (xyz is None or obj.get("continuous") is not True or
                    np.linalg.norm(xyz-sighting["center"])>.025 or
                    (obj.get("identity") or {}).get("product") not in (None,product) or
                    any(v["id"]!=tid for v in confirmed) or conflict):
                del self.package_sightings[product]

    def _record_other_package(self, query, fixed, wrist, readings, proof):
        tid=wrist["id"];reading=readings[tid];product=reading.get("product")
        if (product not in PACKAGES or
                reading.get("reason") not in ("corroborated_by_ocr","distinctive_visible_words") or
                reading.get("observed_view")!="wrist" or reading.get("observed_step")!=wrist.get("source_step") or
                sum(r.get("product")==product for r in readings.values())!=1):
            return
        if ((fixed.get("identity") or {}).get("product") not in (None,product) or
                self.names.get(fixed["id"]) not in (None,product)):
            return
        conflicts=[name for name,old in self.package_sightings.items()
                   if (name==product)!=(old["fixed_id"]==fixed["id"])]
        if conflicts:
            for name in conflicts:
                del self.package_sightings[name]
            return
        if product==query:
            return
        self.package_sightings[product]={"fixed_id":fixed["id"],"center":position(fixed),
            "evidence":dict(proof,reason="strict incidental wrist reading with unique depth correspondence",
                            observed_while_querying=query,
                            wrist_evidence={"reason":"unique_readable_package","readings":readings})}

    def _combine_package_views(self, query, fixed, wrist, readings, proof):
        tid,wid=fixed["id"],wrist["id"]
        value=readings[wid]
        for key in list(self.partial_views):
            if key[0]==tid and value.get("model_category") not in (key[1],"unknown"):
                del self.partial_views[key]
        if (fixed.get("continuous") is not True or not package_fragment_turn(query,value) or
                value.get("observed_step")!=proof["wrist_source_step"] or value.get("observed_view")!="wrist" or
                any(w!=wid and r.get("product")==query for w,r in readings.items()) or
                self.names.get(tid) not in (None,query)):
            return None
        current=dict(proof,unique_fixed_and_wrist=True,continuous=True,fixed_center=position(fixed))
        past=self.partial_views.setdefault((tid,query),[])
        for earlier in past:
            pair=[earlier,current]
            joined=joined_package_words(query,tid,pair)
            if joined:
                return {"reason":"overlapping letters from two independently located views of one stationary can",
                        "fixed_id":tid,"assembled_words":joined,"views":pair}
        if not past or past[-1]["wrist_source_step"]!=current["wrist_source_step"]:
            past.append(current)
            del past[:-3]
        return None

    def locate(self, query, between=(), exclude=()):
        scene=self._scene(queries=BASIC[self.task]) if query in PACKAGES else self._scene()
        candidates=[v for v in self._instances(scene,query)
                    if v["id"] not in exclude and position(v) is not None]
        decision=scene.get("labels",{}).get(query,{})
        chosen=None; method="vision"; evidence=decision.get("evidence")
        if between:
            if len(between)!=2:
                self._gap(query,"two reference IDs are required","S1",candidates=candidates)
                return None
            anchor1,anchor2=(self._track(s,scene) for s in between)
            if anchor1 is None or anchor2 is None:
                self._gap(query,"reference no longer visible","S1",candidates=candidates,evidence={"anchors":between})
                return None
            chosen=between_objects(candidates,anchor1,anchor2)
            method="two-reference spatial relation"
            evidence={"anchors":list(between),"anchor_queries":[self.names.get(s) for s in between],
                      "anchor_centers":[center(anchor1),center(anchor2)],
                      "candidate_centers":{v["id"]:center(v) for v in candidates}}
        elif decision.get("status")=="accepted" and decision.get("id"):
            chosen=next((v for v in candidates if v["id"]==decision["id"]),None)
        elif query in self.package_sightings:
            self._check_package_sightings(scene)
            sighting=self.package_sightings.get(query)
            if sighting:
                chosen=next((v for v in candidates if v["id"]==sighting["fixed_id"]),None)
                if chosen is not None:
                    method="previous wrist text revalidated on the same continuous fixed track"
                    evidence=dict(sighting["evidence"],revalidated_step=int(self.obs["step"]))
        elif query not in PACKAGES and len(candidates)==1:
            chosen=candidates[0];method="single segmented category"
            evidence={"category":query,"bbox":chosen["bbox"],"score":chosen.get("score")}
        if chosen is None or not evidence:
            visible=self._instances(scene,query)
            self._gap(query,"no unique grounded selection","S1",candidates=visible,
                      evidence=evidence or decision.get("evidence"))
            return None
        return self._remember(query,chosen,[v["id"] for v in candidates],method,evidence)

    def _track(self, tid, scene=None, expected=None):
        if not tid or tid not in self.names:return None
        if scene is None:scene=self._scene()
        query=self.names[tid]
        if query=="middle drawer handle" and expected is not None and self.drawer_template is not None:
            registered=self._registered_drawer(scene)
            if registered is not None:
                middle=registered[0][1]
                return middle if np.linalg.norm(middle["registered_center"]-expected)<=.045 else None
            if isinstance(self.ik,PandaIK):
                return None
        found=[v for v in scene["instances"] if v["id"]==self.ids.get(tid) and position(v) is not None]
        # A label-supported ID cannot survive a later affirmative, conflicting product reading.
        if len(found)==1:
            obj=found[0]
            reading=obj.get("identity",{}).get("product")
            if query in PACKAGES and reading is not None and reading!=query:return None
            if query in PACKAGES and any(q!=query and d.get("id")==obj["id"] and d.get("status")=="accepted"
                                         for q,d in scene.get("labels",{}).items() if q in PACKAGES):
                return None
            if expected is not None and np.linalg.norm(position(obj)-expected)>.045:
                return None
            return obj
        reference=getattr(self,"_pick_surface",None)
        if query=="black bowl" and not self.held and not self.release_pending and reference and reference["tid"]==tid:
            forbidden={v for k,v in self.ids.items() if k!=tid}
            association=bowl_fragment(reference["points"],scene["instances"],forbidden)
            if association:
                current,proof=association
                if expected is not None and np.linalg.norm(position(current)-expected)>.045:return None
                previous=self.ids.get(tid);self.ids[tid]=current["id"]
                for witness in getattr(self,"_rim_views",[]):
                    if witness["id"]==previous:witness["id"]=current["id"]
                self._event("surface_association",query,tid,previous_id=previous,current_id=current["id"],**proof)
                return current
        # Recover a lost fixed-view ID only if absolute, independently observed product text
        # and the measured physical translation agree uniquely. Spatial bowl aliases stay unknown.
        if query not in PACKAGES or expected is None:return None
        d=scene.get("labels",{}).get(query,{})
        if not d and query in PACKAGES:
            read=[v for v in scene["instances"] if v.get("identity",{}).get("product")==query]
            if len(read)==1:d={"id":read[0]["id"],"status":"accepted","evidence":read[0]["identity"]}
        if d.get("status")!="accepted" or not d.get("id") or not d.get("evidence"):return None
        near=[v for v in self._instances(scene,query) if position(v) is not None and np.linalg.norm(position(v)-expected)<.025]
        if len(near)!=1 or near[0]["id"]!=d["id"] or d["id"] in self.ids.values():return None
        self.ids[tid]=d["id"]
        return near[0]

    def _available(self):
        return self.turns<self.max_turns and int(self.obs.get("remaining_steps",1))>0

    def _allowed_pad_path(self, start, goal, target, width):
        """Only the distal, object-facing pad surfaces may graze the item on final insertion."""
        if not len(target):
            return False
        delta=goal[:3,3]-start[:3,3]
        spin=rotation_error(goal[:3,:3],start[:3,:3])
        count=max(1,int(np.ceil(max(np.linalg.norm(delta)/.004,np.linalg.norm(spin)/.06))))
        q=self.obs["gripper_qpos"]
        for alpha in np.linspace(0.,1.,count+1):
            pose=start.copy()
            pose[:3,3]=start[:3,3]+alpha*delta
            pose[:3,:3]=Rotation.from_rotvec(alpha*spin).as_matrix()@start[:3,:3]
            hits=hand_volume(target,pose,self.cal,width)
            if not hits.any():continue
            if (1.-alpha)*np.linalg.norm(delta)>.012 or (1.-alpha)*np.linalg.norm(spin)>.08:
                return False
            x,y,z=((target[hits]-self.cal.pad_center(pose,q))@pose[:3,:3]).T
            # panda_gripper.xml pad half-extents are 8/4/8 mm. Its inner face is
            # 0.5 mm inside the measured finger joint, with the 2 mm sweep margin.
            inner=(np.abs(np.abs(y)-(width/2-.0005))<=.002)&(np.abs(x)<=.010)&(np.abs(z)<=.010)
            if not inner.all():return False
        return True

    def _attached_obstacles(self,cloud,protected=None):
        held=getattr(self,"held",None)
        if held is None or held.kind!="can" or not self.holding(held.track_id):return cloud
        step=int(self.obs["step"])
        scene=self._scene();instances=scene["instances"]
        matches_now=[o for o in instances if o["id"]==self.ids.get(held.track_id)]
        if len(matches_now)!=1:return cloud
        obj=matches_now[0];center=position(obj);hand=np.asarray(self.obs["eef_pos"])
        if center is None or np.linalg.norm(center-hand-held.offset_at(measured_pose(self.obs)[:3,:3]))>.045:return cloud
        if not .0015<opening(self.obs)<.079 or abs(opening(self.obs)-held.contact_opening)>=.016:return cloud
        if __package__:from .providers.attached_edge import retained_obstacles
        else:from providers.attached_edge import retained_obstacles
        keep=retained_obstacles(cloud,self.obs,obj,instances,center,held.radius,hand[2]-held.below[1],
                                hand[2]+held.above,self.carry_surface_reference,protected)
        if not np.all(keep):
            self._event("attached_edge_filter",held.query,held.track_id,source_step=step,
                        removed_points_xyz=cloud[~keep],radius_m=.015,edge_pixels=2)
            return cloud[keep]
        return cloud

    def _ok_path(self, pose, cloud, payload=None, start=None, protected=None, inflation=.002, contact=None, pre_target=None):
        self._path_reason=None
        if self.ik is None:
            try:self.ik=PandaIK.installed()
            except Exception as exc:
                self._event("provider_error",provider="panda_kinematics",message=str(exc))
                raise
        feasible=bool(self.ik.feasible(pose,self.obs))
        if not feasible:
            self._path_reason="inverse kinematics rejected endpoint"
            return False,False
        initial = measured_pose(self.obs) if start is None else start
        width = min(self.cal.maximum_opening_m,max(.001,opening(self.obs)))
        if isinstance(self.ik,PandaIK):
            step=int(self.obs["step"])
            cached=self.self_depth_cache
            if cached is None or cached[0]!=step:
                shape=np.asarray(self.obs["depth"]["agentview"]).squeeze().shape
                depth=public_panda_surface(shape).render(self.obs)
                cached=self.self_depth_cache=(step,depth,None,None)
            if cached[2] is not cloud:
                obstacles=cloud[~self_matches(self.obs,cloud,cached[1])]
                self.self_depth_cache=(step,cached[1],cloud,obstacles)
            cloud=self.self_depth_cache[3]
            if contact is not None:
                contact=contact[~self_matches(self.obs,contact,cached[1])]
            if pre_target is not None:
                pre_target=pre_target[~self_matches(self.obs,pre_target,cached[1])]
            # The older swept-volume helper omits the whole initial analytic hand.
            # Put back everything in that box not actually explained by robot depth.
            retained=cloud[hand_volume(cloud,initial,self.cal,width,.003)]
            if len(retained):
                protected = retained if protected is None else np.vstack((protected, retained))
        if payload is not None:
            cloud=self._attached_obstacles(cloud,protected)
        if pre_target is not None:
            protected=pre_target if protected is None else np.vstack((protected,pre_target))
        if contact is not None and not self._allowed_pad_path(initial,pose,contact,width):
            self._path_reason="target intersects the hand outside permitted distal pad contact"
            return feasible,False
        clear=path_clear(initial,pose,cloud,self.cal,width,payload=payload,protected=protected,inflation=inflation)
        if not clear:self._path_reason="observed obstacle in swept hand or payload volume"
        return feasible,bool(clear)

    def _moving_aliases(self, target, scene, prior, protected):
        """Reproject depth with two measured motions. Keep the source support in its world frame."""
        from scipy.ndimage import convolve
        m=geometry.mask(target); before=prior["mask"]; old_aliases=prior.get("aliases",{})
        guard=np.empty((0,3)); none=np.zeros_like(m)
        if not old_aliases or prior.get("eef_pose") is None:return none,guard
        obs=self.obs; k=np.asarray(obs["camera_intrinsics"]["agentview"]); t=np.asarray(obs["camera_extrinsics"]["agentview"])
        if not np.allclose(k,prior["intrinsics"]) or not np.allclose(t,prior["camera"],atol=1e-6):return none,guard
        motion=position(target)-prior["center"]; hand=measured_pose(obs); old_hand=prior["eef_pose"]
        projected=(hand@np.linalg.inv(old_hand))@np.r_[prior["center"],1.]
        if (motion[2]<.012 or np.linalg.norm(motion)>.18 or
                np.linalg.norm(projected[:3]-position(target))>.012):return none,guard
        def overlap(one,two):
            n=np.count_nonzero(one&two)
            return n>=.93*min(one.sum(),two.sum()) and n>=.65*np.count_nonzero(one|two)
        pairs={}
        for other in scene:
            key=other["id"]
            if key in protected or key not in old_aliases:continue
            a,b=geometry.mask(other),old_aliases[key]
            if a is not None and overlap(m,a) and overlap(before,b):pairs[key]=(a,b)
        if not pairs:return none,guard
        z=np.asarray(obs["depth"]["agentview"]).squeeze(); z0=prior["depth"]
        yy,xx=np.indices(m.shape)
        def world(depth):
            pc=np.stack(((xx-k[0,2])*depth/k[0,0],(yy-k[1,2])*depth/k[1,1],depth),axis=-1)
            return pc@t[:3,:3].T+t[:3,3]
        xyz=world(z); old_xyz=world(z0);valid=np.isfinite(z)&(z>.02)&(z<3.)
        delta=old_hand@np.linalg.inv(hand)
        def project(old):
            pc=(old-t[:3,3])@t[:3,:3]
            xy=np.divide(pc[:,:,:2],pc[:,:,2,None],out=np.zeros_like(pc[:,:,:2]),where=pc[:,:,2,None]>.02)
            uv=np.rint(xy*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
            u,v=uv[:,:,0],uv[:,:,1]
            seen=(u>=0)&(v>=0)&(u<m.shape[1])&(v<m.shape[0])&(pc[:,:,2]>.02)
            u=u.clip(0,m.shape[1]-1);v=v.clip(0,m.shape[0]-1)
            # Same scan ray changed, source lookup matches metric depth, and same world
            # surface is no longer observed at its source depth (it may now be occluded).
            ok=(valid&seen&(np.abs(z0-z)>=.008)&(np.abs(z0[v,u]-pc[:,:,2])<=.006)&
                (np.abs(z[v,u]-z0[v,u])>=.004))
            return u,v,ok
        estimates=[project(xyz-motion),project(xyz@delta[:3,:3].T+delta[:3,3])]
        retained=np.zeros_like(m);extra=np.zeros_like(m)
        protected_mask=np.zeros_like(m)
        for o in scene:
            other=geometry.mask(o)
            if o["id"]==target["id"] or other is None:continue
            if o["id"] not in pairs:
                # A smaller submask of the target can share its interior, never its outside fringe.
                protected_mask|=other&~m
        old_edge=distance_transform_edt(~before)<=4.
        edge=(distance_transform_edt(~m)<=2.)&~m&~protected_mask&(xyz[:,:,2]>prior["support"]+.015)
        kernel=np.ones((7,7),np.int16)
        for alias,initial in pairs.values():
            good=alias.copy()
            for u,v,ok in estimates:good&=ok&initial[v,u]&old_edge[v,u]
            core=alias&m
            core_yx=np.argwhere(core); matching_yx=np.argwhere(good&core)
            if len(matching_yx)<32:continue
            # Evidence has to cover the object, not a single mobile patch on a static plate.
            middle=np.median(core_yx,axis=0)
            sectors=(matching_yx[:,0]>=middle[0]).astype(int)*2+(matching_yx[:,1]>=middle[1])
            if (np.min(np.bincount(sectors,minlength=4))<6 or
                    np.any(np.ptp(matching_yx,axis=0)<.5*np.ptp(core_yx,axis=0))):continue
            n=convolve(core.astype(np.int16),kernel,mode="constant")
            votes=convolve((good&core).astype(np.int16),kernel,mode="constant")
            extra|=edge&good&(votes>=8)&(votes>=.65*n)
            # At lift-off a plate under the bowl might have been partly occluded later.
            # Carrying the foreground is no evidence that the old low surface moved.
            retained|=initial&np.isfinite(z0)&(z0>.02)&(z0<3.)&(old_xyz[:,:,2]<=prior["support"]+.015)
        return extra,old_xyz[retained]

    def _motion_cloud(self, ignored, *, contact_surface=False):
        if len(ignored)!=1:
            return (rgbd_cloud(self.obs,ignored),np.empty((0,3))) if contact_surface else rgbd_cloud(self.obs,ignored)
        obj=ignored[0]
        track=next((key for key,real in self.ids.items() if real==obj.get("id")),None)
        m=geometry.mask(obj)
        if self.names.get(track) not in (*PACKAGES,"black bowl") or m is None:
            cloud=rgbd_cloud(self.obs,ignored)
            return (cloud,points(obj)) if contact_surface else cloud
        prior=self.carry_surface_reference
        prior=prior if self.grip>0 and prior is not None and prior["id"]==track else None
        support=prior["support"] if prior is not None else table_height(rgbd_cloud(self.obs,[obj]),points(obj))
        other_ids={v for k,v in self.ids.items() if k!=track}
        scene=self._scene()["instances"]
        widened=m.copy() if support is None else lift_target_mask(self.obs,obj,scene,support,prior,other_ids)
        guards=np.empty((0,3))
        if prior is not None and self.holding(track):
            added,guards=self._moving_aliases(obj,scene,prior,other_ids)
            widened|=added
        for other in scene:
            if other["id"] in other_ids and geometry.mask(other) is not None:
                widened &= ~geometry.mask(other)
        cloud=rgbd_cloud(self.obs,[dict(mask=widened)])
        if len(guards):cloud=np.vstack((cloud,guards))
        if not contact_surface:return cloud
        surface=rgbd_cloud(self.obs,[dict(mask=~widened)],stride=1)
        return cloud,np.vstack((surface,points(obj)))

    def _move(self, goal, ignored=(), payload=None, protected_ids=(), *, phase="move", focus=None, kind=None):
        self.checks=(None,None)
        if focus is None and ignored:
            focus=next((k for k,v in self.ids.items() if v==ignored[0].get("id")),None)
        query=self.names.get(focus,"")
        start_step=int(self.obs["step"])
        is_pick=phase in ("pregrasp","grasp_contact")
        target=self._track(focus) if is_pick else None
        origin=target;previous=None
        def report(status,reason,attempt):
            err,angle=residual(goal,self.obs) if rigid(goal) else (None,None)
            self._event("motion_check",query,focus,phase=phase,status=status,reason=reason,attempt=attempt,
                        start_step=start_step,ik_checked=self.checks[0],
                        path_clear=self.checks[1] if self.checks[0] else None,residual_m=err,angle_rad=angle,
                        previous_residual_m=previous[0] if previous else None,remaining_macro=self.max_turns-self.turns,
                        goal_xyz=goal[:3,3] if rigid(goal) else None,eef_xyz=self.obs["eef_pos"])
            return status=="arrived"
        if not self._available():return report("rejected","macro or physics budget exhausted",0)
        if not rigid(goal):return report("rejected","invalid target pose",0)
        cap=3 if phase=="grasp_contact" else (1 if phase=="rim_test_lift" else 2)
        for attempt in range(1,cap+1):
            self.checks=(None,None)
            if is_pick and (target is None or approach_drift(origin,target,kind)>.013):
                return report("rejected","target disappeared or moved before approach",attempt)
            guards=[self._track(tid) for tid in protected_ids]
            if any(g is None for g in guards):return report("rejected","protected object is no longer observed",attempt)
            guard=np.vstack([points(g) for g in guards]) if guards else None
            if phase=="grasp_contact":
                cloud,surface=self._motion_cloud([target],contact_surface=True)
                self.checks=self._ok_path(goal,cloud,protected=guard,contact=surface)
            elif phase=="pregrasp":
                self.checks=self._ok_path(goal,self._motion_cloud(()),protected=guard,pre_target=points(target))
            else:
                self.checks=self._ok_path(goal,self._motion_cloud(ignored),payload,protected=guard)
            if not self.checks[0]:return report("rejected","inverse kinematics rejected endpoint",attempt)
            if not self.checks[1]:return report("rejected",self._path_reason or "swept volume blocked",attempt)
            if not self._available():return report("rejected","macro or physics budget exhausted",attempt)
            previous=residual(goal,self.obs)
            old_eef=np.array(self.obs["eef_pos"])
            aa=Rotation.from_matrix(goal[:3,:3]).as_rotvec()
            self.turns+=1
            self.api.move_to(*goal[:3,3].tolist(),rx=float(aa[0]),ry=float(aa[1]),rz=float(aa[2]),gripper=self.grip)
            err,angle=residual(goal,self.obs)
            if err<=POS_TOL and angle<=ROT_TOL:return report("arrived","measured pose within tolerance",attempt)
            if attempt==cap:return report("failed","bounded corrections used with residual outside tolerance",attempt)
            if not self._available():return report("failed","budget exhausted with residual outside tolerance",attempt)
            if attempt==2:
                gain=previous[0]-err
                if self.max_turns-self.turns<4:
                    return report("failed","remaining macro budget cannot cover correction and grasp verification",attempt)
                if angle>ROT_TOL:return report("failed","measured rotation is still outside tolerance",attempt)
                if err<=POS_TOL or gain<.0008 or err-POS_TOL>gain:
                    return report("failed","measured positional convergence cannot reach tolerance in one more correction",attempt)
            elif previous[0]+.10*previous[1]-(err+.10*angle)<.010:
                return report("failed","measured pose stalled",attempt)
            report("correcting","measured progress; rechecking the scene before repeating",attempt)
            if is_pick:
                target=self._track(focus,expected=position(origin))
                continue
            fresh=[]
            for old in ignored:
                key=next((k for k,real in self.ids.items() if real==old["id"]),None)
                expected=position(old)
                if self.grip>0:expected=expected+np.asarray(self.obs["eef_pos"])-old_eef
                obj=self._track(key,expected=expected)
                if obj is None:return report("failed","moving object missing on recheck",attempt)
                fresh.append(obj)
            ignored=fresh
        return False

    def _jaw(self, close):
        if not self._available():return False
        self.grip=1 if close else -1;self.turns+=1
        if close:self.api.close_gripper()
        else:
            self.carry_surface_reference=None
            self.api.open_gripper()
        return True

    def _await_payload_open(self,initial,release_pose,track_id,container_id,avoid):
        """Measure the opening at the release pose. Spend a macro only while the fingers progress."""
        minimum=max(.066,initial+.002)
        previous=initial
        for attempt in range(3):
            now=opening(self.obs)
            if np.isfinite(now) and minimum<=now<=.095:return True
            if (attempt==2 or self.grip>=0 or not np.isfinite(now) or now<=previous+.001
                    or self.max_turns-self.turns<2 or not self._available()):return False
            err,angle=residual(release_pose,self.obs)
            if err>POS_TOL or angle>ROT_TOL:return False
            obj=self._track(track_id);container=self._track(container_id)
            neighbors=[self._track(t) for t in avoid]
            if obj is None or container is None or any(n is None for n in neighbors):return False
            if not self._opening_clear(obj,container,neighbors=neighbors):return False
            step=int(self.obs["step"]);current=measured_pose(self.obs)
            r=Rotation.from_matrix(current[:3,:3]).as_rotvec()
            self.turns+=1
            self.api.move_to(*current[:3,3].tolist(),rx=float(r[0]),ry=float(r[1]),rz=float(r[2]),gripper=-1)
            if int(self.obs["step"])<=step:return False
            previous=now
        return False

    def _close_for(self, pending):
        if self.pending is not None or self.held is not None or not self._available():
            return False
        self.pending = pending
        return self._jaw(True)

    def _recover_pending(self):
        pending = self.pending
        if pending is None:
            return self.grip < 0 and self.held is None
        if self.held is not None or not self._available():
            return False
        if pending.drawer is not None and self.grip<0:
            self._event("grip_recovery",pending.query,pending.track_id,safe_to_open=False,
                        reason="drawer opening already requested; current release has not been verified",
                        opening_m=opening(self.obs),eef_xyz=self.obs["eef_pos"])
            return False
        scene = self._scene()
        now = self._track(pending.track_id, scene) if pending.drawer is None or not isinstance(self.ik,PandaIK) else None
        safe = False
        reason = "the jaws may carry an unsupported object"
        if now is not None and pending.drawer is None:
            # Opening over the pick source is permitted only while the ORIGINAL object
            # is visibly resting there and the hand is at the original contact pose.
            # A failed lift, occlusion, or a high transfer residual does not establish this.
            actual_support = table_height(rgbd_cloud(self.obs,[now]),points(now))
            pos_error, angle_error = residual(pending.contact_pose,self.obs)
            edge = float(np.quantile(points(now)[:,2],.03))
            stable = (actual_support is not None and abs(actual_support-pending.support_z)<=.006
                      and -.006<=edge-actual_support<=.010
                      and np.linalg.norm(position(now)-pending.source_xyz)<=.012
                      and abs(position(now)[2]-pending.source_xyz[2])<=.003
                      and abs(self.obs["eef_pos"][2]-pending.contact_pose[2,3])<=.004
                      and pos_error<=.009 and angle_error<=ROT_TOL)
            if stable:
                view = self._check_wrist(pending.query,now)
                safe = view is True or (view is False and opening(self.obs)<=.0015)
                if safe:
                    reason = "visibly supported target at the original contact pose"
        elif pending.drawer is not None and isinstance(self.ik,PandaIK):
            # Recover a grip only with an actual closed-jaw observation. Failed
            # perception after sending open is not permission to issue a second open.
            reason="opening already requested or the cabinet attachment cannot be re-observed"
            if self.grip>0:
                registered=self._registered_drawer(scene,allow_lower_occlusion=pending.measured_drawer_pulls>=2)
                if registered is not None:
                    (low,current,high),_=registered
                    c=current["registered_center"];base=pending.anchors
                    stable=(np.linalg.norm(high["registered_center"]-base[1])<=.012 and
                            (np.linalg.norm(low["registered_center"]-base[0])<=.012 if low is not None else
                             bool(current.get("lower_occlusion"))))
                    delta=c-pending.source_xyz;axis=pending.drawer.outward
                    attached=(stable and base[0][2]+.012<c[2]<base[1][2]-.012 and delta@axis>=-.009
                              and np.linalg.norm(delta-(delta@axis)*axis)<=.014
                              and residual(pending.contact_pose,self.obs)[1]<=.10)
                    if attached:
                        pose=measured_pose(self.obs)
                        sep=self.cal.pad_center(pose,self.obs["gripper_qpos"])-c
                        empty_outside=(opening(self.obs)<=.0015 and -.004<=sep@axis<=.16
                                       and np.linalg.norm(sep-(sep@axis)*axis)<=.018)
                        safe=self._drawer_release_witness(current,pending.drawer,recovery=True,empty_outside=empty_outside)
                        reason=("correct attached handle at measured pads" if safe else
                                "current finger gap does not establish a safe recovery release")
        elif now is not None:
            # The gripped middle handle is attached. Two independent cabinet landmarks
            # and the local handle/hand separation must still confirm that association.
            model = pending.drawer
            handles = {v["id"]:center(v) for v in self._instances(scene,"drawer handle") if center(v) is not None}
            cabinets=[v for v in self._instances(scene,"cabinet") if v["id"]==pending.cabinet_id]
            live_model=drawer_geometry(self._instances(scene,"drawer handle"),cabinets[0]) if len(cabinets)==1 else None
            if (live_model is not None and live_model.handle["id"]==pending.track_id and live_model.anchors==model.anchors
                    and model.outward@live_model.outward>=.98 and abs((live_model.front_point-model.front_point)@model.outward)<=.012
                    and all(a in handles for a in model.anchors)):
                low,high = (handles[a] for a in model.anchors)
                stable = all(np.linalg.norm(cur-start)<=.012 for cur,start in zip((low,high),pending.anchors))
                middle = center(now)
                pad = self.cal.pad_center(measured_pose(self.obs),self.obs["gripper_qpos"])
                shift = middle-pending.source_xyz
                off_axis = np.linalg.norm(shift-(shift@model.outward)*model.outward)
                separation=pad-middle
                empty_outside=(opening(self.obs)<=.0015 and -.004<=separation@model.outward<=.16
                               and np.linalg.norm(separation-(separation@model.outward)*model.outward)<=.018)
                safe = (stable and low[2]+.012<middle[2]<high[2]-.012 and off_axis<=.014
                        and shift@model.outward>=-.009 and (np.linalg.norm(separation)<=.030 or empty_outside)
                        and residual(pending.contact_pose,self.obs)[1]<=.10)
                if safe:
                    close_view = self._scene("wrist",("drawer handle","gripper finger","can","carton","bowl"))
                    geom = {"instances":close_view["instances"],"labels":{}}
                    handle_between=wrist_confirmation(geom,self.obs,"drawer handle")
                    loose = any(wrist_confirmation(geom,self.obs,q) is not False for q in ("can","carton","bowl")
                                if any(matches(v,q) for v in geom["instances"]))
                    safe = not loose and ((handle_between is True and np.linalg.norm(separation)<=.030) or
                                          (handle_between is False and opening(self.obs)<=.0015))
                    if safe:
                        reason = "cabinet-mounted handle corroborated by the wrist; no loose item in the finger gap"
        self._event("grip_recovery",pending.query,pending.track_id,safe_to_open=bool(safe),
                    reason=reason,opening_m=opening(self.obs),eef_xyz=self.obs["eef_pos"])
        if not safe:
            return False
        previous=opening(self.obs)
        if pending.drawer is not None:opening_pose=measured_pose(self.obs)
        if not self._jaw(False):
            return False
        actual=opening(self.obs)
        if pending.drawer is not None and actual<.066:
            def observed_at_recovery():
                if not isinstance(self.ik,PandaIK):return False
                row=self._registered_drawer(self._scene(),allow_lower_occlusion=pending.measured_drawer_pulls>=2)
                return row is not None and np.linalg.norm(row[0][1]["registered_center"]-c)<=.010
            if not self._await_drawer_open(pending.track_id,previous,opening_pose,observed_at_recovery):return False
            actual=opening(self.obs)
        if actual<.066 or (previous<.066 and actual<=previous+.005):
            return False
        self.pending=None
        retreat = -pending.contact_pose[:3,2] * .04
        if self._available() and pending.drawer is None:
            self._move(translated(measured_pose(self.obs),retreat))
        return True

    def _contact_event(self,tid,goal):
        self._event("contact",self.names[tid],tid,goal_xyz=goal[:3,3],eef_xyz=self.obs["eef_pos"],
                    goal_quat_xyzw=Rotation.from_matrix(goal[:3,:3]).as_quat(),eef_quat_xyzw=self.obs["eef_quat"],
                    path_clear=self.checks[1],ik_checked=self.checks[0])

    @staticmethod
    def _different_product(reading,query,duplicate_milk=False):
        product=reading.get("product")
        if duplicate_milk and reading.get("model_category",product)=="milk":
            return any("milk" in re.findall(r"[a-z]+",str(line.get("text","")).lower())
                       for line in reading.get("ocr",[]) if line.get("score",0)>=.75)
        if product not in (None,"","unknown"):
            return product!=query
        if reading.get("model_category") not in ("milk","other"):
            return False
        observed=" ".join([str(reading.get("visible_words","")),
                           *(str(line.get("text","")) for line in reading.get("ocr",[]) if line.get("score",0)>=.75)]).strip().lower()
        # Generic words from the requested label alone cannot identify a different can.
        return any(len(word)>=4 for word in re.findall(r"[a-z]+",observed)) and not any(word in observed for word in query.split())

    def _inspection_candidates(self, scene, query, exclude):
        readings = scene.get("labels", {}).get(query, {}).get("evidence") or {}
        known = {self.ids.get(v, v) for v in (*exclude, *self.names)}
        candidates = []
        objects=self._instances(scene, query)
        identities={v["id"]:v.get("identity") or readings.get("readings",{}).get(v["id"],{}) for v in objects}
        duplicate_milk=sum(r.get("model_category",r.get("product"))=="milk" for r in identities.values())>1
        for obj in objects:
            if (obj["id"] in known or (query,obj["id"]) in self.ruled_out
                    or not matches(obj, "can") or position(obj) is None):
                continue
            if self._different_product(identities[obj["id"]],query,duplicate_milk):
                continue
            fit = cylinder_fit(points(obj))
            if fit is None and matches(obj, "carton"):
                extent = np.ptp(np.quantile(points(obj), [.05,.95], axis=0), axis=0)
                if extent[2] < .025 and max(extent[:2]) > 2.4 * extent[2]:
                    # A top face can also be all that is visible of a tall, occluded can.
                    # Exclude the flat package only when its visible top is near its support.
                    support = table_height(rgbd_cloud(self.obs),points(obj))
                    if support is not None and np.quantile(points(obj)[:,2],.95) - support < .034:
                        continue
            distance = np.linalg.norm(position(obj) - self.obs["eef_pos"])
            candidates.append((fit is None, distance, obj))
        candidates.sort(key=lambda row: row[:2])
        return [item for _, _, item in candidates]

    def _inspection_route(self, target, direction, query, *, exact_side=False):
        start = measured_pose(self.obs)
        cloud = rgbd_cloud(self.obs)
        lift = translated(start, [0., 0., .065])
        deferred = []
        for distance,tilt in ((.185,54.),(.195,50.),(.175,58.),(.22,38.),(.245,38.),(.245,28.)):
            for offset in ((0.,) if exact_side else (0., 60., -60., 120., -120., 180.)):
                theta = np.deg2rad(offset)
                c, s = np.cos(theta), np.sin(theta)
                side = np.array([[c, -s], [s, c]]) @ direction
                side = side / np.linalg.norm(side)
                key = (query, target["id"], *np.round(side, 2))
                if key in self.looked:
                    continue
                goal = side_view_pose(target, side, self.cal, start[:3,:3], tilt, distance)
                feasible, clear = self._ok_path(goal, cloud)
                if feasible and clear:
                    return key, [goal]
                if feasible:
                    deferred.append((key, goal))
        if deferred and self.turns+2 <= self.max_turns and all(self._ok_path(lift, cloud)):
            for key, goal in deferred:
                # A preview of segment two; _move rechecks both IK and depth after the actual lift.
                if all(self._ok_path(goal, cloud, start=lift)):
                    return key, [lift, goal]
        return None, []

    def _remember_inspection_pose(self, fixed, wrist, reading, eye):
        improvements={}
        if reading.get("observed_view")!="wrist" or reading.get("observed_step")!=wrist.get("source_step"):
            return improvements
        xyz=position(fixed)
        if xyz is None:return improvements
        direction=eye[:2]-xyz[:2]
        if np.linalg.norm(direction)<=.03:return improvements
        for product in PACKAGES:
            clue=partial_label_view(product,reading)
            if clue is None or self.names.get(fixed["id"]) not in (None,product):continue
            key=(fixed["id"],product);previous=self.reading_poses.get(key)
            size=partial_text_coverage(product,reading);step=wrist["source_step"]
            turn=clue[1]
            if previous and np.linalg.norm(previous["center"]-xyz)<.020:
                if size<=previous.get("coverage",0) or step<=previous["step"]:continue
                advance=observed_azimuth_step(previous["direction"],direction)
                if advance is not None and fixed.get("continuous") is True:
                    turn=advance
                    improvements[product]=(size,advance,direction.copy())
                    self._event("inspection_text_growth",product,fixed["id"],source_step=step,
                                prior_step=previous["step"],previous_letters=previous["coverage"],current_letters=size,
                                azimuth_step_deg=advance,reason="more label letters at a measured camera angle")
            self.reading_poses[key]={"direction":direction.copy(),"center":xyz.copy(),
                "turn":turn,"step":step,"coverage":size}
            self._event("inspection_pose_hint",product,fixed["id"],partial_word=clue[0],visible_letters=size,
                        preferred_azimuth_delta_deg=turn,source_step=step,
                        reason="partial text saved for a camera revisit; product unconfirmed")
        return improvements

    def look_closer(self, query, exclude=(), side="auto"):
        if side not in ("auto","left","right") or query not in PACKAGES or self.held is not None or self.pending is not None or self.release_pending or self.grip>0:
            return None
        previous=measured_pose(self.obs)
        if previous[2,2]<-.80:self._survey_attitude=previous[:3,:3].copy()
        known = self.locate(query, exclude=exclude)
        if known:
            return known
        if not (set(self.obs.get("camera_intrinsics",{})) & {"wrist","robot0_eye_in_hand"}) or "wrist" not in self.obs.get("depth",{}):
            self._gap(query,"side reading requires public wrist intrinsics and aligned metric depth","S1")
            return None
        initial = self._scene(queries=BASIC[self.task])
        candidates = self._inspection_candidates(initial, query, exclude)
        side_origin = np.asarray(self.obs["eef_pos"])[:2].copy()
        moves = 0
        sign=-1 if side=="right" else 1
        first_angle=0. if side=="auto" else np.deg2rad(45.*sign)
        alternate=np.deg2rad(70.*sign)
        scan=((first_angle,candidates[:2]),(alternate,candidates[:2]),(first_angle,candidates[2:]),(alternate,candidates[2:]))
        schedule=deque((angle,obj,None) for angle,group in scan for obj in group)
        # A clue encountered while looking for a different product can guide the next
        # camera visit. Preserve its actual eye direction, not the current hand direction.
        guided=[]
        for obj in candidates:
            hint=self.reading_poses.get((obj["id"],query))
            if hint is None or np.linalg.norm(position(obj)-hint["center"])>=.020:continue
            delta=hint["turn"] if side=="auto" else abs(hint["turn"])*sign
            for offset in ((delta,-delta) if side=="auto" else (delta,2*delta)):
                guided.append((np.deg2rad(offset),obj,hint["direction"]))
        schedule.extendleft(reversed(guided))
        followup=None
        extra_used=False
        matched_views=0
        arrived_views=0
        available_focus=None
        while self._available():
            if moves<3 and schedule:
                angle,original,from_eye=schedule.popleft()
            elif followup is not None and not extra_used:
                _,angle,original,from_eye=followup
                extra_used=True
            else:
                break
            origin_key=() if from_eye is None else tuple(np.round(from_eye/np.linalg.norm(from_eye),2))
            key = (query, original["id"], "scan" if from_eye is None else "fragment", round(float(angle), 3),origin_key)
            if key in self.looked or (query,original["id"]) in self.ruled_out:
                continue
            self.looked.add(key)
            fixed = self._scene()
            live = [v for v in self._inspection_candidates(fixed, query, exclude)
                    if v["id"] == original["id"] and np.linalg.norm(position(v)-position(original)) < .026]
            if len(live) != 1:
                continue
            target = live[0]
            toward = side_origin-position(target)[:2] if from_eye is None else from_eye
            if np.linalg.norm(toward) < .03:
                camera = self.obs.get("camera_extrinsics", {}).get("agentview")
                if camera is not None:
                    toward = np.asarray(camera)[:2, 3]-position(target)[:2]
            if np.linalg.norm(toward) < .01:
                toward = np.array([1., 0.])
            ca, sa = np.cos(angle), np.sin(angle)
            side_direction = np.array([[ca, -sa], [sa, ca]]) @ toward
            view_key, route = self._inspection_route(target, side_direction, query, exact_side=from_eye is not None or first_angle!=0.)
            if not route:
                continue
            self.looked.add(view_key)
            n = self.turns
            arrived = all(self._move(goal) for goal in route)
            moves += int(self.turns > n)
            if not arrived:
                continue
            arrived_views+=1
            fixed = self._scene()
            # All packages, including excluded cans, can physically occlude this candidate.
            physical = [v for v in self._instances(fixed,query) if position(v) is not None]
            targets = [v for v in physical if v["id"]==target["id"] and np.linalg.norm(position(v)-position(target))<.026]
            if len(targets) != 1:
                continue
            coarse = self._scene("wrist", ("can", "carton"))
            associations=[(v,fits_wrist_mask(targets[0],v,self.obs,self.cal))
                          for v in coarse["instances"] if matches(v,"can")]
            coarse_hits = [v for v,ok in associations if ok is True]
            actual = measured_pose(self.obs)
            mount = EYE_FROM_SITE.copy()
            mount[2] = -self.cal.site_z_m
            eye = actual[:3,3] + actual[:3,:3] @ mount
            baskets=self._instances(fixed,"basket")
            if len(baskets)==1:
                retained=[]
                for item,ok in associations:
                    # Never silence positive evidence for the target. An ambiguous wrist
                    # component may be rejected only using an independent fixed-view depth.
                    support=None if ok is not None else wrist_on_basket(
                        geometry.mask(item),geometry.mask(baskets[0]),self.obs,eye,actual[:3,:3])
                    if support is None:
                        retained.append((item,ok))
                    else:
                        self._event("wrist_background",query,target["id"],wrist_id=item["id"],
                                    basket_id=baskets[0]["id"],evidence=support)
                associations=retained
            self._event("inspection_view",query,target["id"],eye_xyz=eye,optical_axis_world=actual[:3,2],
                        fixed_target_xyz=position(targets[0]),wrist_ids={v["id"]:ok for v,ok in associations})
            if len(coarse_hits)!=1 or any(ok is None for _,ok in associations):
                continue
            if any(fits_wrist_mask(v,coarse_hits[0],self.obs,self.cal) is not False
                   for v in physical if v["id"]!=target["id"]):
                continue
            matched_views+=1
            available_focus=target["id"]
            wrist = self._scene("wrist", (query,))
            decision = wrist.get("labels", {}).get(query, {})
            readings = (decision.get("evidence") or {}).get("readings",{})
            duplicate_milk=sum(r.get("model_category",r.get("product"))=="milk" for r in readings.values())>1
            aligned=[v for v in wrist["instances"] if matches(v,"can") and
                     np.array_equal(geometry.mask(v),geometry.mask(coarse_hits[0]))]
            if len(aligned)==1:
                row=aligned[0]
                if row["id"] in readings:
                    proof={
                        "reason":"single projected wrist candidate; model classification and OCR are recorded separately",
                        "fixed_id":target["id"],"wrist_id":row["id"],"wrist_bbox":row["bbox"],
                        "wrist_source_camera":"wrist","wrist_source_step":row["source_step"],
                        "eye_xyz":eye,"optical_axis_world":actual[:3,2],
                        "readings":{row["id"]:readings[row["id"]]}}
                    self._event("inspection_reading",query,target["id"],evidence=proof)
                    growth=self._remember_inspection_pose(targets[0],row,readings[row["id"]],eye).get(query)
                    if growth:
                        quality,step_deg,direction=growth
                        if side=="auto" or np.sign(step_deg)==sign:
                            # Both proposals still go through the live IK and swept-volume checks.
                            # Recheck a shorter move in the same direction if the full increment is blocked.
                            next_angle=np.deg2rad(step_deg)
                            moves_forward=[(next_angle,targets[0],direction),(next_angle*.60,targets[0],direction)]
                            schedule.extendleft(reversed(moves_forward))
                            if not extra_used:
                                followup=(quality,*moves_forward[0])
                    self._record_other_package(query,targets[0],row,readings,proof)
                    joined=self._combine_package_views(query,targets[0],row,readings,proof)
                    if joined is not None:
                        return self._remember(query,targets[0],[v["id"] for v in physical],
                                              "complete label reconstructed from overlapping wrist views",joined)
                    hint=package_fragment_turn(query,readings[row["id"]])
                    if hint and not extra_used:
                        token,delta=hint
                        cylinder=cylinder_fit(points(targets[0]))
                        xy=cylinder.xy if cylinder is not None else position(targets[0])[:2]
                        direction=eye[:2]-xy
                        if np.linalg.norm(direction)>.03 and (followup is None or len(token)>followup[0]):
                            followup=(len(token),np.deg2rad(delta),original,direction)
                            self._event("inspection_hint",query,target["id"],partial_word=token,
                                        preferred_azimuth_delta_deg=delta,source_step=row["source_step"],
                                        reason="partial word reserves one view after the broad search; identity remains unknown")
            negative = [v for v in wrist["instances"] if matches(v,"can")
                        and self._different_product(readings.get(v["id"],{}),query,duplicate_milk)
                        and fits_wrist_mask(targets[0],v,self.obs,self.cal) is True]
            if len(negative)==1 and np.array_equal(geometry.mask(negative[0]),geometry.mask(coarse_hits[0])):
                self.ruled_out.add((query,target["id"]))
                continue
            choices = [v for v in wrist["instances"] if v["id"]==decision.get("id") and matches(v,"can")]
            if len(choices)!=1 or decision.get("status")!="accepted" or not decision.get("evidence"):
                continue
            match = choices[0]
            if not np.array_equal(geometry.mask(match),geometry.mask(coarse_hits[0])):
                if geometry.mask(match) is None or geometry.mask(coarse_hits[0]) is None:
                    continue
                a,b=geometry.mask(match),geometry.mask(coarse_hits[0])
                if a.shape!=b.shape or np.sum(a & b)<.70*np.sum(a | b):
                    continue
            if fits_wrist_mask(targets[0],match,self.obs,self.cal) is not True:
                continue
            return self._remember(query,targets[0],[v["id"] for v in physical],
                "side-view wrist text with a unique projected fixed-view can",
                {"wrist_evidence":decision["evidence"],"wrist_id":match["id"],"fixed_id":target["id"],
                 "eye_xyz":eye,"optical_axis_world":actual[:3,2],"wrist_bbox":match["bbox"],
                 "wrist_source_camera":match.get("source_camera"),"wrist_source_step":match.get("source_step")})
        if matched_views:
            status="unreadable_product"
            reason="The wrist and fixed camera matched the package, but the observed printing did not establish its identity"
        elif arrived_views:
            status="ambiguous_wrist_match"
            reason="The wrist view could not be uniquely associated with a measured fixed-view package"
        else:
            status="no_reachable_new_view"
            reason="No new supported and reachable camera view was completed within the available actions"
        self._gap(query,reason,"S1",candidates=candidates)
        self._event("inspection_outcome",query,available_focus,status=status,reason=reason,
                    moved_views=arrived_views,matched_views=matched_views,requested_side=side)
        return None

    def _check_wrist(self, query, tracked):
        """Require independent target measurements inside the actual Panda pad volume."""
        category = "can" if query in PACKAGES else "black bowl"
        pose = measured_pose(self.obs)
        volume, evidence = wrist_pad_observation(self.obs, pose, self.cal)
        tid = tracked["id"] if tracked is not None else None
        def finish(result, reason):
            self._event("wrist_geometry", query, tid, wrist_between=result, reason=reason, evidence=evidence)
            return result
        if volume is None or tracked is None:
            return finish(None, evidence.get("reason", "no continuous fixed target"))
        wrist = self._scene("wrist", (category, "carton") if query in PACKAGES else ("black bowl", "bowl"))
        marked = []
        touching_masks = 0
        for obj in wrist["instances"]:
            visible = geometry.mask(obj)
            if visible is None or visible.shape != volume.shape:
                return finish(None, "wrist candidate has no aligned mask")
            pix = np.argwhere(visible & volume)
            touching_masks += int(len(pix) > 0)
            if len(pix)>=5:
                marked.append((obj, len(pix), np.ptp(pix, axis=0)))
        evidence["wrist_candidates"] = {obj["id"]: n for obj,n,_ in marked}
        if not marked:
            return finish(False, "no measured target surface between the physical inner pads")
        if len(marked)!=1 or not matches(marked[0][0], category):
            return finish(None, "several or insufficiently resolved wrist candidates inside the gap")
        _, count, spread = marked[0]
        exclusive = touching_masks == 1
        closed_can = query in PACKAGES and self.grip > 0 and self.pending is not None
        if not wrist_surface_resolved(count, spread, int(volume.sum()), exclusive=exclusive, closed_can=closed_can):
            return finish(None, "wrist target has insufficient independent surface support at the pads")
        evidence["target_fraction_of_all_gap_depth"] = round(count / int(volume.sum()), 4)
        evidence["single_thin_closed_can_surface"] = bool(min(spread) < 2)
        pad = self.cal.pad_center(pose, self.obs["gripper_qpos"])
        def in_jaws(obj, minimum=6):
            p = points(obj)
            if len(p) < minimum:
                return False
            local = (p-pad) @ pose[:3,:3]
            near = ((abs(local[:,0])<=.029) & (abs(local[:,1])<=opening(self.obs)/2+.013)
                    & (abs(local[:,2])<=.023))
            return np.count_nonzero(near)>=3
        fixed=self._scene()
        physical = self._instances(fixed, query) if query in PACKAGES else [
            v for v in fixed["instances"] if matches(v,"bowl") or matches(v,category)]
        plausible = []
        aliases = []
        target_mask = geometry.mask(tracked)
        for candidate in physical:
            if not in_jaws(candidate):
                continue
            m = geometry.mask(candidate)
            if (candidate["id"]!=tracked["id"] and m is not None and target_mask is not None
                    and m.shape==target_mask.shape and m.any()
                    and np.max(np.abs(np.asarray(candidate["bbox"])-tracked["bbox"]))<=2
                    and np.sum(m & target_mask)>=.95*m.sum()):
                # A partial mask of the same surface can have a second ID. Every ray it
                # adds near the grasp must still be tested against the measured fixed depth.
                unique = rgbd_cloud(self.obs,[{"mask": ~(m & ~target_mask)}],stride=1)
                if not in_jaws({"points":unique},minimum=3):
                    aliases.append(candidate["id"])
                    continue
            plausible.append(candidate["id"])
        evidence["same_surface_candidates"] = aliases
        evidence["fixed_candidates"] = plausible
        if plausible != [tracked["id"]]:
            return finish(None, "fixed camera cannot uniquely confirm the tracked target at the pads")
        target_wrist = marked[0][0]
        correspondence = fits_wrist_mask(tracked, target_wrist, self.obs, self.cal)
        if correspondence is not True:
            return finish(None, "fixed target and wrist mask lack unique depth correspondence")
        return finish(True, "unique measured target surface in the physical finger gap")

    def _geometric_grasps(self, obj, kind):
        p=points(obj);obs=self.obs;q=obs["eef_quat"];j=obs["gripper_qpos"]
        if kind=="rim":
            rims=rim_options(p,np.asarray(obs["eef_pos"]))
            return [(self.cal.pose_at(c,[0,0,-1],n,q,j),width) for c,n,width in rims],rims
        cylinder=cylinder_fit(p)
        if cylinder is None or 2*(cylinder.radius+cylinder.uncertainty)>.076:return [],None
        bottom,top=np.quantile(p[:,2],[.04,.96])
        xyz=np.r_[cylinder.xy,max(bottom+.008,top-min(.026,.35*(top-bottom)))]
        poses=[]
        for angle in (0.,np.pi/2,np.pi/4,-np.pi/4):
            poses.append((self.cal.pose_at(xyz,[0,0,-1],[np.cos(angle),np.sin(angle),0],q,j),2*cylinder.radius))
        return poses,cylinder

    def _rank_grasps(self, obj, kind):
        self.plan_stats={"observed_points":len(points(obj)),"geometry_candidates":0,"generated":0,
                         "generated_after_shape_filter":0,"width_rejections":0,"object_collisions":0,
                         "pre_ik":0,"pre_collisions":0,"goal_ik":0,"goal_collisions":0}
        if len(points(obj))<32:return []
        geom,geometry=self._geometric_grasps(obj,kind)
        self.plan_stats["geometry_candidates"]=len(geom)
        if not geom:return []
        p=points(obj);obs=self.obs
        key=(int(obs["step"]),obj["id"])
        cache=getattr(self,"_grasp_generation",{})
        cache=self._grasp_generation={k:v for k,v in cache.items() if k[0]==key[0]}
        try:
            if key not in cache:
                if hasattr(self.grasps, "start_episode"):
                    role = next((self.names[k] for k, v in self.ids.items() if v == obj["id"]), kind)
                    cache[key] = self.grasps.candidates(p, role=role)
                else:
                    cache[key] = self.grasps.candidates(p)
            raw=cache[key]
        except Exception as exc:
            self._event("provider_error",provider="graspgen",message=str(exc))
            raise
        self.plan_stats["generated"]=len(raw)
        candidates=[]
        for base,score in raw:
            if not rigid(base) or not np.isfinite(score):continue
            pose=self.cal.from_generator(base,obs["eef_quat"],obs["gripper_qpos"])
            site=self.cal.pad_center(pose,obs["gripper_qpos"]);closing=pose[:3,1]
            if pose[2,2]>-.22:continue
            if kind=="rim":
                valid=[(np.linalg.norm(site-c),w) for c,n,w in geometry
                       if abs(closing@n)>.7 and np.linalg.norm(site-c)<.016]
                if not valid:continue
                width=min(valid,key=lambda v:v[0])[1]
            else:
                if (np.linalg.norm(site[:2]-geometry.xy)>max(.010,geometry.uncertainty+.005)
                        or abs(closing[2])>.35 or not np.quantile(p[:,2],.12)<site[2]<np.quantile(p[:,2],.98)):
                    continue
                width=2*geometry.radius
            candidates.append((pose,width,"graspgen"))
        self.plan_stats["generated_after_shape_filter"]=len(candidates)
        candidates.extend((pose,width,"observed single rim" if kind=="rim" else "observed cylinder") for pose,width in geom)
        return candidates

    @staticmethod
    def _distinct_grasp(a,b):
        # Interchanging the Panda fingers does not create a second physical grasp.
        return (np.linalg.norm(a[:3,3]-b[:3,3])>=.014 or a[:3,2]@b[:3,2]<np.cos(.27)
                or abs(a[:3,1]@b[:3,1])<np.cos(.27))

    def _pregrasp_waypoint(self, pre, obj, full):
        """A single checked relay via raised hand or raised pregrasp in the observed workspace."""
        if self.max_turns-self.turns<6:return None
        start=measured_pose(self.obs); target=points(obj)
        cloud=full
        if isinstance(self.ik,PandaIK) and self.self_depth_cache is not None:
            cloud=full[~self_matches(self.obs,full,self.self_depth_cache[1])]
        line=pre[:2,3]-start[:2,3]
        length=np.linalg.norm(line)
        if length<.025:return None
        along=(cloud[:,:2]-start[:2,3])@(line/length)
        dist=np.linalg.norm(cloud[:,:2]-(start[:2,3]+np.clip(along,0.,length)[:,None]*line/length),axis=1)
        level=max(start[2,3],pre[2,3])
        obstructing=(dist<=.075)&(along>=0)&(along<=length)&(cloud[:,2]>=min(start[2,3],pre[2,3])-.040)&(cloud[:,2]<=level+.065)
        if not obstructing.any():return None
        height=max(level+.015,float(cloud[obstructing,2].max())+.025,np.quantile(target[:,2],.96)+.035)
        if height-level>.09:return None
        candidates=[]
        for base in (pre,start):
            waypoint=base.copy();waypoint[2,3]=height
            cost=np.linalg.norm(waypoint[:3,3]-start[:3,3])+np.linalg.norm(pre[:3,3]-waypoint[:3,3])
            candidates.append((cost,waypoint))
        for _,waypoint in sorted(candidates,key=lambda pair:pair[0]):
            if (all(self._ok_path(waypoint,full,pre_target=target)) and
                    all(self._ok_path(pre,full,start=waypoint,pre_target=target))):return waypoint
        return None

    def _select(self,obj,kind,approach_m):
        step=int(self.obs["step"]); tracked=tuple(sorted(self.ids.items()))
        key=(step,obj["id"],kind,float(approach_m),tracked)
        cache=getattr(self,"_grasp_cache",{})
        if key in cache:
            plans,self.plan_stats=cache[key]
            return plans,True
        cache=self._grasp_cache={k:v for k,v in cache.items() if k[0]==step}
        full=self._motion_cloud(()); cloud,target=self._motion_cloud([obj],contact_surface=True)
        robust=[];fallback=[];blocked=[]
        examples=[]
        def rejected(reason):
            if len(examples)<12:
                examples.append({"source":source,"width_m":float(width),"pre_xyz":pre[:3,3],
                                 "contact_xyz":goal[:3,3],"reason":reason})
        for goal,width,source in self._rank_grasps(obj,kind):
            if any(not self._distinct_grasp(goal,p[1]) for p in robust):
                self.plan_stats["similar_grasps"]=self.plan_stats.get("similar_grasps",0)+1
                continue
            approach=goal[:3,2]
            pre=translated(goal,-approach_m*approach)
            if width+.003>min(self.cal.maximum_opening_m,opening(self.obs)):
                self.plan_stats["width_rejections"]+=1
                rejected("observed jaw width leaves insufficient insertion clearance")
                continue
            pre_ik,pre_clear=self._ok_path(pre,full,pre_target=points(obj))
            if not pre_ik or not pre_clear:
                self.plan_stats["pre_ik" if not pre_ik else "pre_collisions"]+=1
                rejected("pregrasp: "+self._path_reason)
                if pre_ik and len(blocked)<4:blocked.append((pre,goal,width,source))
                continue
            goal_ik,goal_clear=self._ok_path(goal,cloud,start=pre,contact=target)
            if not goal_ik or not goal_clear:
                self.plan_stats["goal_ik" if not goal_ik else "goal_collisions"]+=1
                if self._path_reason.startswith("target intersects"):self.plan_stats["object_collisions"]+=1
                rejected("contact: "+self._path_reason)
                continue
            choice=(pre,goal,width,source,None)
            if kind!="rim" or self._ok_path(goal,cloud,start=pre,inflation=.007,contact=target)[1]:
                robust.append(choice)
            else:fallback.append(choice)
            if len(robust)==3:break
        for choice in fallback:
            if len(robust)>=3:break
            if all(self._distinct_grasp(choice[1],p[1]) for p in robust):robust.append(choice)
        for pre,goal,width,source in blocked:
            if len(robust)>=3:break
            if not all(self._distinct_grasp(goal,p[1]) for p in robust):continue
            if not all(self._ok_path(goal,cloud,start=pre,contact=target)):continue
            waypoint=self._pregrasp_waypoint(pre,obj,full)
            if waypoint is not None:robust.append((pre,goal,width,source,waypoint))
        self.plan_stats["rejection_examples"]=examples
        cache[key]=(robust,self.plan_stats)
        return robust,False

    def grasp_options(self,track_id,kind,approach_m=.055):
        query=self.names.get(track_id,"")
        valid=(isinstance(approach_m,(int,float)) and not isinstance(approach_m,bool) and .035<=approach_m<=.085
               and ((kind=="rim" and query=="black bowl") or (kind=="can" and query in PACKAGES)))
        plans=[];reason=None;cache_hit=False;stats={};previous_step=None
        if not valid:reason="ungrounded track, unsupported grasp kind or approach distance"
        elif self.grip>0 or self.held is not None or self.pending is not None or self.release_pending:
            reason="gripper unavailable for an open approach"
        else:
            obj=self._track(track_id)
            if obj is None:reason="selected fixed-view object lost"
            else:
                plans,cache_hit=self._select(obj,kind,approach_m)
                lookup=(track_id,kind,float(approach_m))
                history=self._option_steps=getattr(self,"_option_steps",{})
                previous_step=history.get(lookup)
                history[lookup]=int(self.obs["step"])
                stats=self.plan_stats
                if not plans:reason="no observed, reachable grasp with a clear approach"
        options=[dict(rank=i,source=src,source_step=int(self.obs["step"]),width_m=float(w),pre_xyz=p[:3,3].tolist(),contact_xyz=g[:3,3].tolist(),
                      pre_quat_xyzw=Rotation.from_matrix(p[:3,:3]).as_quat().tolist(),
                      contact_quat_xyzw=Rotation.from_matrix(g[:3,:3]).as_quat().tolist(),
                      pre_waypoints=[] if via is None else [{"xyz":via[:3,3].tolist(),"quat_xyzw":Rotation.from_matrix(via[:3,:3]).as_quat().tolist()}],
                      extra_macro_cost=int(via is not None),
                      ik_checked=True,path_clear=True,pre_ik=True,pre_clear=True,contact_ik=True,contact_clear=True)
                 for i,(p,g,w,src,via) in enumerate(plans)]
        self._event("grasp_plan",query,track_id,status="available" if options else "rejected",
                    phase="enumerate",reason=reason,options=options,cache_hit=cache_hit,exclusions=stats,
                    previous_source_step=previous_step,refresh_reason=(
                        "public observation changed; candidates were recomputed"
                        if previous_step is not None and previous_step!=int(self.obs["step"]) else None),
                    ik_checked=True if options else None,path_clear=True if options else None,
                    angle_rad=None,residual_m=None)
        return options

    def _disocclude(self,obj):
        p=position(obj);now=measured_pose(self.obs)
        # Move the gripper away from the camera/object ray, above the object's top.
        side=now[:2,3]-p[:2]
        if np.linalg.norm(side)<.025:side=np.array([1.,0.])
        side=side/np.linalg.norm(side)
        goal=now.copy();goal[:2,3]=p[:2]+.095*side
        goal[2,3]=max(now[2,3],np.quantile(points(obj)[:,2],.96)+.105)
        return self._move(goal)

    def _rim_surface(self,obj):
        p=points(obj)
        if isinstance(self.ik,PandaIK) and len(p):
            step=self.obs["step"]; cached=self.self_depth_cache
            if cached is None or cached[0]!=step:
                depth=public_panda_surface(np.asarray(self.obs["depth"]["agentview"]).squeeze().shape).render(self.obs)
                self.self_depth_cache=cached=(step,depth,None,None)
            p=p[~self_matches(self.obs,p,cached[1])]
        return p

    def _record_rim_view(self,tid,obj):
        m=geometry.mask(obj)
        if m is None:return
        step=int(self.obs["step"]);history=getattr(self,"_rim_views",[])
        if history and history[-1]["step"]==step:return
        sup=table_height(rgbd_cloud(self.obs,[obj]),points(obj))
        if sup is None:return
        other_ids={v for k,v in self.ids.items() if k!=tid}
        region=lift_target_mask(self.obs,obj,self._scene()["instances"],sup,None,other_ids)
        history.append(dict(id=obj["id"],step=step,raw=m.copy(),region=region,bbox=np.array(obj["bbox"]),
                            depth=np.asarray(self.obs["depth"]["agentview"]).squeeze().copy(),
                            xyz=position(obj),surface=points(obj).copy(),K=np.asarray(self.obs["camera_intrinsics"]["agentview"]),
                            T=np.asarray(self.obs["camera_extrinsics"]["agentview"])))
        self._rim_views=history[-3:]

    def _rim_probe_target(self,tid,obj,support):
        """Restore static, twice-observed bowl pixels lost as the closing hand occludes the bowl."""
        m=geometry.mask(obj)
        if m is None:return obj
        obs=self.obs;k=np.asarray(obs["camera_intrinsics"]["agentview"]);t=np.asarray(obs["camera_extrinsics"]["agentview"])
        d=np.asarray(obs["depth"]["agentview"]).squeeze()
        witnesses=[r for r in getattr(self,"_rim_views",[]) if r["id"]==obj["id"] and r["step"]<obs["step"] and
                   (np.linalg.norm(position(obj)-r["xyz"])<=.014 or stationary_fragment(r.get("surface",[]),points(obj)) is not None)
                   and np.allclose(k,r["K"]) and np.allclose(t,r["T"])]
        if len(witnesses)<2:return obj
        votes=sum(r["region"]&(abs(r["depth"]-d)<=.0015) for r in witnesses)
        # Named neighboring objects and distinct masks always protect their pixels.
        other_ids={v for key,v in self.ids.items() if key!=tid};excluded=np.zeros_like(m)
        for other in self._scene()["instances"]:
            om=geometry.mask(other)
            if other["id"]==obj["id"] or om is None:continue
            box=np.asarray(other["bbox"]);extent=box[2:]-box[:2]
            def covers_surface(r):
                ref=r["raw"];joint=np.maximum(0,np.minimum(box[2:],r["bbox"][2:])-np.maximum(box[:2],r["bbox"][:2]))
                box_union=np.prod(extent)+np.prod(r["bbox"][2:]-r["bbox"][:2])-np.prod(joint)
                return (np.prod(joint)>=.70*box_union and (om&ref).sum()>=.90*min(om.sum(),ref.sum()) and
                        om.sum()>=.25*ref.sum())
            duplicate=any(covers_surface(r) for r in witnesses)
            if other["id"] in other_ids or not duplicate:excluded|=om
        yy,xx=np.indices(d.shape)
        h=d*((xx-k[0,2])/k[0,0]*t[2,0]+(yy-k[1,2])/k[1,1]*t[2,1]+t[2,2])+t[2,3]
        restored=(votes>=2)&~excluded&(h>support+.010)&np.isfinite(d)&(d>.02)&(d<3.)
        return dict(obj,mask=m|restored)

    def _rim_witness(self,tid,obj,goal,width,reference=None):
        """An isolated upper-rim patch at the actual fingertips, independently of the wrist label."""
        from scipy.spatial import cKDTree
        if obj is None:return None
        p=self._rim_surface(obj)
        if len(p)<32 or not .001<=width<=.022:return None
        err,angle=residual(goal,self.obs)
        if err>POS_TOL or angle>ROT_TOL:return None
        pose=measured_pose(self.obs);gap=opening(self.obs);pad=self.cal.pad_center(pose,self.obs["gripper_qpos"])
        high=np.quantile(p[:,2],.82);center=np.median(p,axis=0)
        def patch(cloud):
            local=(cloud-pad)@pose[:3,:3]
            return cloud[(abs(local[:,0])<=.018)&(abs(local[:,1])<=min(.024,gap/2+.004))&
                         (abs(local[:,2])<=.022)&(cloud[:,2]>=high-.006)]
        observed=patch(p)
        if len(observed)<6 or np.linalg.norm(np.median(observed,axis=0)[:2]-center[:2])<.022:return None
        ext=np.ptp((observed-pad)@pose[:3,:3],axis=0)
        if ext[0]<.008 or ext[1]>.022:return None
        support=p if reference is None else np.vstack((p,reference["points"]))
        tree=cKDTree(support); m=geometry.mask(obj);known={v for k,v in self.ids.items() if k!=tid}
        for other in self._scene()["instances"]:
            if other["id"]==obj["id"]:continue
            local=patch(self._rim_surface(other))
            if len(local)<3:continue
            om=geometry.mask(other)
            if other["id"] in known or om is None or m is None:return None
            masks=[m] if reference is None or reference["mask"] is None else [m,reference["mask"]]
            overlap=max(np.sum(om&ref)/max(1,min(om.sum(),ref.sum())) for ref in masks)
            if overlap<.85 or np.count_nonzero(tree.query(local)[0]>.004)>=3:return None
        return dict(points=p,mask=m,count=len(observed),span=ext,residual=err,angle=angle,step=int(self.obs["step"]))

    def _rim_motion(self,tid,closed,raised,target,initial_pose,prior_gap,jaw_at_close,support,width):
        """Compare the grasped surface, from two fixed-camera depth measurements, to the moving hand."""
        from scipy.spatial import cKDTree
        if closed is None or raised is None or target is None or raised.get("id")!=tid or target.get("id")!=tid:return None,None
        def sample(p):
            # Same spatial sampling rule on both observations, with no hand prediction.
            idx=np.unique(np.floor(p/.004).astype(int),axis=0,return_index=True)[1]
            return p[idx[np.linspace(0,len(idx)-1,min(128,len(idx)),dtype=int)]]
        a=sample(closed["points"]);b=sample(self._rim_surface(raised))
        if min(len(a),len(b))<32:return None,None
        p=np.median(a,axis=0);q=np.median(b,axis=0);d=q-p
        first=initial_pose[:3,3];last=measured_pose(self.obs)[:3,3];hand=last-first
        qa=np.quantile(a[:,2],[.03,.15,.85]);qb=np.quantile(b[:,2],[.03,.15,.85])
        ja=opening(self.obs)
        proof=dict(source_step=closed["step"],source_camera="agentview",source_id=tid,raised_id=raised["id"],
                   upper_rim_points=closed["count"],patch_span_m=closed["span"],close_pose_residual_m=closed["residual"],
                   close_pose_angle_rad=closed["angle"],before_opening_m=prior_gap,at_close_opening_m=jaw_at_close,
                   expected_rim_width_m=width,before_surface_xyz=a,after_surface_xyz=b)
        # An indicated displacement alone may be caused by a change in visible silhouette.
        shape=(np.quantile(cKDTree(b).query(a+d)[0],.60)<=.010 and
               np.quantile(cKDTree(a).query(b-d)[0],.60)<=.010)
        displacement=(min(hand[2],d[2])>=.015 and np.linalg.norm(hand-d)<=.018 and
                      np.min(qb-qa)>=.008 and np.max(np.abs(qb-qa-d[2]))<=.014)
        clamp=(prior_gap-jaw_at_close>.012 and .0015<jaw_at_close<min(.079,width+.013) and
               .0015<ja<min(.079,width+.013))
        if not (clamp and shape and displacement and -.008<=qa[0]-support<=.025):return None,proof
        below=carried_measurement({"points":a},{"points":b},first,last,support,(),True,ja,rim_motion=True)
        return below,proof

    def _can_alternative(self,tid,original,old_geometry,plans):
        if self.grip>0 or opening(self.obs)<.066 or self.pending is not None or self.max_turns-self.turns<6:
            return None
        current=self._track(tid,expected=position(old_geometry))
        if current is None or approach_drift(old_geometry,current,"can")>.013:return None
        full=self._motion_cloud(());cloud,surface=self._motion_cloud([current],contact_surface=True)
        for idx,(pre,goal,width,src,_) in enumerate(plans[1:],1):
            if not self._distinct_grasp(goal,original):continue
            if not all(self._ok_path(goal,cloud,start=pre,contact=surface)):continue
            ik,direct=self._ok_path(pre,full,pre_target=points(current));via=None
            if not ik:continue
            if not direct:
                via=self._pregrasp_waypoint(pre,current,full)
                if via is None:continue
            self._event("grasp_plan",self.names[tid],tid,phase="alternate",status="selected",
                        reason="open, motion-free contact refusal; distinct next rank including new return path checked",
                        requested_rank=idx,source=src,pre_xyz=pre[:3,3],contact_xyz=goal[:3,3],ik_checked=True,path_clear=True)
            return pre,goal,width,src,via
        return None

    def _approach_selection(self,track_id,obj,kind,plan):
        pre,goal,width,source,via=plan;query=self.names[track_id]
        for waypoint in ((via,pre) if via is not None else (pre,)):
            current=self._track(track_id,expected=position(obj))
            if current is None or approach_drift(obj,current,kind)>.013:
                self._gap(query,"target lost or displaced on the planned pregrasp path","S2",track_id)
                return None,False
            if not self._move(waypoint,phase="pregrasp",focus=track_id,kind=kind):return None,False
        before=self._track(track_id,expected=position(obj))
        if before is None or approach_drift(obj,before,kind)>.013:
            self._gap(query,"target lost or displaced after pregrasp","S2",track_id)
            return None,False
        if kind=="rim":self._record_rim_view(track_id,before)
        turns=self.turns
        arrived=self._move(goal,[before],phase="grasp_contact",focus=track_id,kind=kind)
        self._contact_event(track_id,goal)
        retry=(not arrived and self.turns==turns and self.checks==(True,False))
        return (before if arrived else None),retry

    def pick(self, track_id, kind, approach_m=.055, lift_m=.032, grasp_rank=0):
        query=self.names.get(track_id,"")
        def reject(reason):
            self._event("grasp_plan",query,track_id,phase="choose",status="rejected",reason=reason,
                        requested_rank=grasp_rank,options=[],residual_m=None,angle_rad=None,ik_checked=None,path_clear=None)
            return False
        if type(grasp_rank) is not int or not 0<=grasp_rank<=2:
            return reject("rank must be 0, 1, or 2")
        if kind not in ("rim","can") or (kind=="rim" and query!="black bowl") or (kind=="can" and query not in PACKAGES):
            return reject("grasp kind does not match a grounded target")
        if (not isinstance(approach_m,(int,float)) or not isinstance(lift_m,(int,float))
                or not .035<=approach_m<=.085 or not .025<=lift_m<=.055):return reject("approach or lift distance out of range")
        if self.held is not None or self.release_pending:return reject("previous payload or release is still active")
        if not self._available():return reject("macro or physics budget exhausted")
        if self.pending is not None and not self._recover_pending():return reject("previous closure cannot be safely recovered")
        if self.grip>0:return reject("gripper is not open")
        obj=self._track(track_id)
        if obj is None:return self._gap(query,"selected fixed-view object lost","S2",track_id)
        if kind=="rim":
            self._pick_surface={"tid":track_id,"points":points(obj).copy()}
            self._rim_views=[]
            self._record_rim_view(track_id,obj)
        options=self.grasp_options(track_id,kind,approach_m)
        if (not options and grasp_rank==0 and kind=="can" and cylinder_fit(points(obj)) is None
                and self._disocclude(obj)):
            obj=self._track(track_id,expected=position(obj))
            if obj is not None:options=self.grasp_options(track_id,kind,approach_m)
        if grasp_rank>=len(options):
            reason="requested grasp rank unavailable" if options else "no observed, reachable grasp with a clear approach"
            self._event("grasp_plan",query,track_id,phase="choose",status="rejected",reason=reason,
                        requested_rank=grasp_rank,options=options,residual_m=None,angle_rad=None,ik_checked=None,path_clear=None)
            return self._gap(query,reason,"S2",track_id,
                             [obj] if obj else [],self.plan_stats)
        chosen=options[grasp_rank]
        plans,_=self._select(obj,kind,approach_m)
        plan=plans[grasp_rank]
        self._event("grasp_plan",query,track_id,phase="choose",status="selected",reason=None,
                    requested_rank=grasp_rank,chosen=chosen,options=options,ik_checked=True,path_clear=True,
                    residual_m=None,angle_rad=None)
        before,retry=self._approach_selection(track_id,obj,kind,plan)
        if before is None and retry and kind=="can" and grasp_rank==0:
            alternative=self._can_alternative(track_id,plan[1],obj,plans)
            if alternative is not None:
                plan=alternative
                before,_=self._approach_selection(track_id,obj,kind,plan)
        if before is None:return False
        pre,goal,width,source,via=plan
        at_contact=self._track(track_id,expected=position(before))
        if at_contact is None:
            return self._gap(query,"fixed target lost or changed position on final approach","S3",track_id,
                             evidence={"prior_center":position(before)})
        pre_wrist=self._check_wrist(query,at_contact)
        rim=self._rim_witness(track_id,at_contact,goal,width) if kind=="rim" else None
        self._event("preclose_observation",query,track_id,fixed_center=position(at_contact),wrist_between=pre_wrist,
                    observed_rim_points=rim["count"] if rim else None,rim_patch_span_m=rim["span"] if rim else None,
                    opening_m=opening(self.obs),expected_width_m=width)
        if rim is not None:self._record_rim_view(track_id,at_contact)
        if pre_wrist is not True and not (pre_wrist is None and rim is not None):
            return self._gap(query,"wrist cannot confirm target in the open finger gap","S3",
                                                   track_id,[at_contact],{"wrist_between":pre_wrist})
        support=table_height(rgbd_cloud(self.obs,[at_contact]),points(at_contact))
        if support is None:return self._gap(query,"no visible support plane beside the object","S3",track_id,[at_contact])
        prior_gap=opening(self.obs)
        if prior_gap < width+.001:
            return self._gap(query,"observed preclosure gap is narrower than selected grasp","S3",track_id,[at_contact],
                             {"opening_m":prior_gap,"expected_width_m":width})
        pending=PendingGrip(track_id,query,measured_pose(self.obs),position(at_contact),support_z=support)
        if not self._close_for(pending):return False
        ok = self._verify_pick(track_id,kind,query,at_contact,goal,source,width,pre_wrist,support,prior_gap,lift_m,rim)
        if ok:
            self.pending=None
        else:
            self._recover_pending()
        return ok

    def _verify_pick(self,track_id,kind,query,at_contact,goal,source,width,pre_wrist,support,prior_gap,lift_m,rim=None):
        jaw=opening(self.obs);contact_pose=measured_pose(self.obs)
        now=self._track(track_id,expected=position(at_contact))
        wrist_closed=self._check_wrist(query,now)
        # A force sensor is not exposed. Contact here means the measured jaws stopped
        # around the object, the object is at the selected pad and the wrist confirms it.
        real_contact=(wrist_closed is True and now is not None and .0015 < jaw < min(.079,width+.013)
                      and prior_gap-jaw>.001 and residual(goal,self.obs)[0]<=POS_TOL)
        closed_rim=self._rim_witness(track_id,now,goal,width,rim) if rim is not None else None
        probe=(not real_contact and kind=="rim" and wrist_closed is not False and closed_rim is not None
               and prior_gap-jaw>.012 and .0015<jaw<min(.079,width+.013))
        self._event("grip_observation",query,track_id,source=source,expected_width_m=width,
                    pre_wrist=pre_wrist,closed_wrist=wrist_closed,opening_m=jaw,contact=real_contact,
                    rim_test_pending=probe,observed_rim_points=closed_rim["count"] if closed_rim else None)
        if not (real_contact or probe):return self._gap(query,"gripper width or wrist disagrees with physical contact","S3",
                                              track_id,[now] if now else [],{"opening_m":jaw,"expected_width_m":width,
                                                                             "wrist_between":wrist_closed})
        lift_goal=translated(contact_pose,np.array([0.,0.,min(lift_m,.035) if probe else lift_m]))
        surface_mask=geometry.mask(now)
        if surface_mask is not None:
            self.carry_surface_reference=carry_reference(self.obs,now,support)
            self.carry_surface_reference["id"]=track_id
            self.carry_surface_reference["eef_pose"]=contact_pose.copy()
            self.carry_surface_reference["aliases"]={o["id"]:geometry.mask(o).copy() for o in self._scene()["instances"]
                if o["id"]!=now["id"] and geometry.mask(o) is not None and np.any(geometry.mask(o)&surface_mask)}
        if probe:
            # The pending jaws might contain the entire bowl. Check its measured envelope on the short probe.
            cur=position(now);off=cur-contact_pose[:3,3];radius=footprint(now)
            payload=(off[:2],radius,max(.003,contact_pose[2,3]-support),max(.003,np.quantile(closed_rim["points"][:,2],.97)-contact_pose[2,3]))
            if query=="black bowl":
                if __package__:from .providers.bowl_profile import probe_payload
                else:from providers.bowl_profile import probe_payload
                payload=probe_payload(payload,contact_pose,getattr(self,"_rim_views",[]),now["id"])
            measured_target=self._rim_probe_target(track_id,now,support)
            if not self._move(lift_goal,[measured_target],payload,phase="rim_test_lift",focus=track_id):return False
        elif not self._move(lift_goal,[now],phase="short_lift",focus=track_id):return False
        raised_pose=measured_pose(self.obs)
        predicted=position(now)+raised_pose[:3,3]-contact_pose[:3,3]
        raised=self._track(track_id,expected=predicted)
        w_lift=self._check_wrist(query,raised)
        below=(carried_measurement(now,raised,contact_pose[:3,3],raised_pose[:3,3],support,
                                  (wrist_closed,w_lift),real_contact,opening(self.obs)) if raised is not None else None)
        proof=None
        if kind=="rim" and below is None and closed_rim is not None and w_lift is not False:
            below,proof=self._rim_motion(track_id,closed_rim,raised,now,contact_pose,prior_gap,jaw,support,width)
        self._event("lift",query,track_id,object_before_xyz=position(now),
                    object_after_xyz=position(raised) if raised else None,eef_before_xyz=contact_pose[:3,3],
                    eef_after_xyz=raised_pose[:3,3],wrist_between=w_lift,
                    same_id=True if raised else None,table_z_m=support,closed_wrist=wrist_closed,
                    evidence_mode="rim_motion" if proof is not None else "two_views",rim_motion=proof,
                    opening_m=opening(self.obs),contact_verified=real_contact or (proof is not None and below is not None),below_interval_m=below,
                    source_bottom_z=float(np.quantile(points(now)[:,2],.03)))
        if raised is None:return False
        if below is None:return self._gap(query,"no confirmed hanging height after the short lift","S3",track_id,[raised],
                                          {"wrist_closed":wrist_closed,"wrist_lifted":w_lift,"support_z_m":support})
        r=footprint(raised)
        if kind=="can":
            fitted=cylinder_fit(points(now))
            if fitted is None:return False
            r=max(r,fitted.radius+fitted.uncertainty)
        self.held=Held(track_id,query,kind,position(raised)-raised_pose[:3,3],r,below,
                       max(.003,float(np.quantile(points(raised)[:,2],.97)-raised_pose[2,3]+.004)),opening(self.obs),
                       raised_pose[:3,:3].copy() if kind=="can" else None)
        self.hold_verified=True
        self.expected[track_id]=position(raised)
        return True

    def _occupied(self, avoid):
        occupied=[]
        for tid in avoid:
            obj=self._track(tid)
            if obj is None:return None
            occupied.append((position(obj)[:2],footprint(obj)))
        return occupied

    def _carried(self):
        if self.held is None:return None
        eef=np.asarray(self.obs["eef_pos"])
        target=self._track(self.held.track_id,expected=eef+self.held.offset_at(measured_pose(self.obs)[:3,:3]))
        jaw=opening(self.obs)
        self.hold_verified=bool(target is not None and .0015<jaw<.079 and abs(jaw-self.held.contact_opening)<.016)
        return target if self.hold_verified else None

    def _align_can(self,held,box,xy,occupied,container,carried,avoid,transit_z,drop_gap,reserve_slot):
        if __package__:from .providers.can_placement import AttachedCan,release_alignment
        else:from providers.can_placement import AttachedCan,release_alignment
        pose=measured_pose(self.obs)
        payload=AttachedCan(held.offset,held.radius,held.below[1],held.above,held.reference_rotation)
        items=[self._track(t) for t in avoid]
        if any(item is None for item in items):return None
        guards=np.vstack([points(container),*(points(item) for item in items)])
        cloud=self._motion_cloud([carried])
        step=int(self.obs["step"]);cached=self.self_depth_cache
        if cached is None or cached[0]!=step:
            cached=self.self_depth_cache=(step,public_panda_surface(np.asarray(self.obs["depth"]["agentview"]).squeeze().shape).render(self.obs),None,None)
        world=self._attached_obstacles(cloud[~self_matches(self.obs,cloud,cached[1])],guards)
        sites=[xy] if reserve_slot else [v[0] for v in box.candidate_sites(held.radius,occupied)[0]]
        result=release_alignment(box,xy,sites,pose,transit_z,payload,self.cal,opening(self.obs),
                                 np.vstack((world,guards)),drop_gap,held.below,lambda q:self.ik.feasible(q,self.obs))
        if result is None:return None
        site,over,gap,angle=result
        self._placement_event(held.track_id,"release_alignment","checked full hand opening and vertical insertion",
                              reached=("support","release_aperture","descent"),site_xy=site,yaw_deg=angle,gap_m=gap)
        return site,over,gap,payload

    def _carry_across(self, goal, obj, payload, protected_ids):
        tid=self.held.track_id;query=self.held.query
        if self._move(goal,[obj],payload,protected_ids,phase="carry",focus=tid):return True
        if self.checks!=(True,False) or self.max_turns-self.turns<6:return False
        obj=self._carried()
        if obj is None:return False
        start=measured_pose(self.obs); line=goal[:2,3]-start[:2,3];length=np.linalg.norm(line)
        if length<.04:return False
        forward=line/length;side=np.array([-forward[1],forward[0]])
        cloud=self._motion_cloud([obj])
        obstacles=[self._track(i) for i in protected_ids]
        if any(v is None for v in obstacles):return False
        anchors=np.vstack([points(v) for v in obstacles]) if obstacles else None
        if isinstance(self.ik,PandaIK) and self.self_depth_cache is not None:
            visible=cloud[~self_matches(self.obs,cloud,self.self_depth_cache[1])]
        else:visible=cloud
        if anchors is not None:visible=np.vstack((visible,anchors))
        # Derive the alternatives from obstacles in the straight transport corridor.
        # Each route still has to pass the full hand and payload checks.
        offset,radius,below,above=payload
        delta=visible[:,:2]-start[:2,3]-offset;along=delta@forward;lateral=delta@side
        near=((along>=0)&(along<=length)&(abs(lateral)<=radius+.02)&
              (visible[:,2]>=min(start[2,3],goal[2,3])-below)&
              (visible[:,2]<=max(start[2,3],goal[2,3])+max(above,.11)))
        if not near.any():return False
        routes=[]
        top=visible[near,2].max()+below+.010
        rise=top-max(start[2,3],goal[2,3])
        if .012<=rise<=.08:
            upper_start=start.copy();upper_goal=goal.copy();upper_start[2,3]=upper_goal[2,3]=top
            routes.append(("above obstacle",[upper_start,upper_goal,goal]))
        for shift in (lateral[near].min()-radius-.012,lateral[near].max()+radius+.012):
            if .015<=abs(shift)<=.10:
                offset3=np.r_[side*shift,0.]
                routes.append(("beside obstacle",[translated(start,offset3),translated(goal,offset3),goal]))
        def length_of(route):
            return sum(np.linalg.norm(b[:3,3]-a[:3,3]) for a,b in zip([start,*route[:-1]],route))
        for label,route in sorted(routes,key=lambda v:length_of(v[1])):
            pairs=list(zip([start,*route[:-1]],route))
            if not all(all(self._ok_path(b,cloud,payload,start=a,protected=anchors)) for a,b in pairs):continue
            self._event("motion_check",query,tid,status="planned",phase="carry_detour",reason=label,
                        ik_checked=True,path_clear=True,waypoints_xyz=[p[:3,3] for p in route],
                        residual_m=None,angle_rad=None)
            for waypoint in route:
                obj=self._carried()
                if obj is None or not self._move(waypoint,[obj],payload,protected_ids,phase="carry_detour",focus=tid):
                    return False
            return True
        self._event("motion_check",query,tid,status="rejected",phase="carry_detour",
                    reason="no fully checked detour around the measured corridor obstacle",routes_checked=len(routes),
                    ik_checked=None,path_clear=None,residual_m=residual(goal,self.obs)[0],angle_rad=residual(goal,self.obs)[1])
        return False

    def _opening_clear(self,carried,container,pose=None,neighbors=()):
        current=measured_pose(self.obs);jaw=opening(self.obs)
        if pose is None:pose=current
        cloud=rgbd_cloud(self.obs,[carried])
        if not len(cloud):return False
        # Remove the actual closed fingers from RGB-D. Known container walls and
        # floor remain obstacles even where a coarse current-hand box overlaps them.
        anchors=np.vstack([points(container),*(points(v) for v in neighbors)])
        if isinstance(self.ik,PandaIK):
            cached=self.self_depth_cache
            if cached is None or cached[0]!=int(self.obs["step"]):
                cached=self.self_depth_cache=(int(self.obs["step"]),public_panda_surface(np.asarray(self.obs["depth"]["agentview"]).squeeze().shape).render(self.obs),None,None)
            cloud=cloud[~self_matches(self.obs,cloud,cached[1])]
            cloud=self._attached_obstacles(cloud,anchors)
        else:cloud=cloud[~hand_volume(cloud,current,self.cal,jaw,.003)]
        cloud=np.vstack((cloud,anchors))
        cloud=cloud[np.linalg.norm(cloud-pose[:3,3],axis=1)<.18]
        return not any(hand_volume(cloud,pose,self.cal,g).any()
                       for g in np.linspace(jaw,self.cal.maximum_opening_m,18))

    def _basket_world_view(self, container, moving_id=None):
        obs=self.obs;mask=geometry.mask(container)
        hidden=[]
        if moving_id in self.ids:
            obj=self._track(moving_id)
            if obj is not None and geometry.mask(obj) is not None:hidden=[obj]
        all_xyz=rgbd_cloud(obs,hidden,stride=1)
        own=rgbd_cloud(obs,[{"mask":~mask},*hidden],stride=1)
        if isinstance(self.ik,PandaIK):
            step=int(obs["step"]);cached=self.self_depth_cache
            if cached is None or cached[0]!=step:
                depth=public_panda_surface(mask.shape).render(obs);self.self_depth_cache=cached=(step,depth,None,None)
            all_xyz=all_xyz[~self_matches(obs,all_xyz,cached[1])];own=own[~self_matches(obs,own,cached[1])]
        return np.asarray(obs["camera_extrinsics"]["agentview"])[:3,3],all_xyz,own

    def _container(self,tid,obj,moving_id=None):
        if obj is None:return None
        m=geometry.mask(obj);p=points(obj)
        if not matches(obj,"basket"):return container_geometry(obj)
        if len(p)<24:return None
        if m is None:
            # Already-segmented public point clouds can establish a floor without a pixel mask.
            # Test footprint coverage and retain all high/low material as obstructions.
            model=container_geometry(obj)
            if model is None:return None
            return geometry.Container(model.hull,model.equations,model.support_z,model.rim_z,
                                      model.floor_equations,model.floor_xy,True,p[abs(p[:,2]-model.support_z)>.008,:2])
        rim=geometry.basket_rim(obj)
        registered=self._basket_memory(tid,obj)
        if rim is None and registered:rim=registered["rim"]
        if rim is None:return None
        cache=getattr(self,"_basket_views",{})
        token=(int(self.obs["step"]),tid,moving_id)
        existing=getattr(self,"_fixed_basket",None)
        if existing is None or existing[0]!=token:
            existing=self._fixed_basket=(token,self._basket_world_view(obj,moving_id))
        views=[existing[1]]
        cached=cache.get(tid)
        if cached is not None:
            prior_hull,prior_z,prior_id,measured=cached
            angles=np.arange(16)*np.pi/8;normals=np.stack((np.cos(angles),np.sin(angles)))
            # Compare the physical outline; changing how many vertices describe one edge
            # must not move the measured rim.
            close=(obj["id"]==prior_id and abs(rim[2]-prior_z)<=.008 and
                   np.max(abs((rim[0]@normals).max(0)-(prior_hull@normals).max(0)))<=.012)
            if close:views.append(measured)
            else:cache.pop(tid)
        if registered:
            views.extend(registered["views"])
            held=getattr(self,"held",None)
            placed=getattr(self,"placed",{}).get(moving_id)
            footprint=held.radius if held else (placed.radius if placed and placed.container_id==tid else None)
            return geometry.measured_basket(obj,views,rim_override=rim,footprint=footprint)
        return geometry.measured_basket(obj,views)

    def _wrist_basket_measurement(self,tid,container,carried):
        obs=self.obs;pose=measured_pose(obs);rim=geometry.basket_rim(container)
        k=obs.get("camera_intrinsics",{}).get("robot0_eye_in_hand")
        if rim is None or k is None:return None
        axes=np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        t=np.eye(4);t[:3,:3]=pose[:3,:3]@axes;t[:3,3]=pose[:3,3]+pose[:3,:3]@EYE_FROM_SITE
        cam=dict(obs,depth={"agentview":obs["depth"]["wrist"]},camera_intrinsics={"agentview":k},camera_extrinsics={"agentview":t})
        d=np.asarray(obs["depth"]["wrist"]).squeeze();robot=public_panda_surface(d.shape).render(cam)
        def clean(cloud):
            world=cloud[~self_matches(cam,cloud,robot)];held=self.held
            if held is None:return world
            own=((np.linalg.norm(world[:,:2]-position(carried)[:2],axis=1)<=held.radius+.005)&
                 (world[:,2]>=pose[2,3]-held.below[1]-.005)&(world[:,2]<=pose[2,3]+held.above+.005))
            return world[~own]
        scene=self._scene("wrist",("basket",));matches_rim=[]
        ctr=(rim[0].min(0)+rim[0].max(0))/2
        for o in scene["instances"]:
            mask=geometry.mask(o)
            if not matches(o,"basket") or mask is None or mask.shape!=d.shape:continue
            material=clean(rgbd_cloud(cam,[{"mask":~mask}],stride=1))
            near=material[abs(material[:,2]-rim[2])<=.009]
            if len(near)<24:continue
            margin=-(near[:,:2]@rim[1][:,:2].T+rim[1][:,2]).max(axis=1)
            marks=near[abs(margin)<=.009,:2]-ctr
            if len(marks)<24:continue
            sectors=(marks[:,0]>0).astype(int)*2+(marks[:,1]>0)
            if np.count_nonzero(np.bincount(sectors,minlength=4)>=4)<3:continue
            matches_rim.append(material)
        if len(matches_rim)!=1:return None
        return t[:3,3],clean(rgbd_cloud(cam,stride=1)),matches_rim[0]

    def _survey_basket(self,tid,container,obj,avoid):
        rim=geometry.basket_rim(container);held=self.held
        if rim is None or held is None or self.max_turns-self.turns<7:return None
        surveyed=self._basket_surveyed=getattr(self,"_basket_surveyed",set())
        if tid in surveyed:return None
        surveyed.add(tid)
        start=measured_pose(self.obs);axis=start[:3,2]
        if axis[2]>-.70:return None
        up=start.copy();up[2,3]=max(start[2,3],rim[2]+held.below[1]+.065)
        eye=up[:3,:3]@EYE_FROM_SITE;ctr=(rim[0].min(0)+rim[0].max(0))/2
        dist=(rim[2]-(up[2,3]+eye[2]))/axis[2]
        if dist<=.04:return None
        # Retain the payload's orientation. Put the can off the optical line toward the central opening.
        toward=start[:2,3]-ctr;toward=toward/max(.001,np.linalg.norm(toward))
        payload=(held.offset[:2],held.radius,held.below[1],held.above)
        neighbors=[self._track(i) for i in avoid]
        if any(v is None for v in neighbors):return None
        guard=np.vstack([points(container),*(points(n) for n in neighbors)])
        cloud=self._motion_cloud([obj])
        if not all(self._ok_path(up,cloud,payload,protected=guard)):return None
        selected=None
        for side in (1.,-1.,0.):
            peek=up.copy();peek[:2,3]=ctr-eye[:2]-dist*axis[:2]+side*toward*min(.045,.3*np.ptp(rim[0],axis=0).min())
            if all(self._ok_path(peek,cloud,payload,start=up,protected=guard)):
                selected=peek;break
        if selected is None:return None
        self._event("basket_survey",held.query,held.track_id,container_id=tid,status="planned",rim_z=rim[2],
                    rim_hull_xy=rim[0],eef_waypoints=[up[:3,3],selected[:3,3]],reason="bottom coverage missing")
        if up[2,3]-start[2,3]>.012 and not self._move(up,[obj],payload,(tid,*avoid),phase="survey_lift",focus=held.track_id):return None
        obj=self._carried()
        if obj is None or not self._move(selected,[obj],payload,(tid,*avoid),phase="survey_above_basket",focus=held.track_id):return None
        obj=self._carried();container=self._track(tid)
        if obj is None or container is None:
            self._event("basket_survey",held.query,held.track_id,container_id=tid,status="unknown",
                        source_step=int(self.obs["step"]),reason="basket or payload not independently tracked after survey")
            return None
        view=self._wrist_basket_measurement(tid,container,obj);live=geometry.basket_rim(container)
        if view is None or live is None:
            self._event("basket_survey",held.query,held.track_id,container_id=tid,status="unknown",
                        source_step=int(self.obs["step"]),source_camera="wrist",
                        reason="no unique calibrated wrist depth mask registered to the measured basket rim")
            return None
        cache=self._basket_views=getattr(self,"_basket_views",{})
        cache[tid]=(live[0].copy(),live[2],container["id"],view)
        result=self._container(tid,container,held.track_id)
        self._event("basket_survey",held.query,held.track_id,container_id=tid,status="measured" if result and result.support_z is not None else "unknown",
                    source_camera="wrist",source_step=int(self.obs["step"]),rim_z=live[2],
                    support_z=result.support_z if result else None,rim_hull_xy=live[0],floor_points=len(result.floor_xy) if result else 0)
        return result

    def place(self, track_id, container_id, avoid=(), reserve_slot=False, clearance_m=.032, drop_gap_m=.016):
        held=self.held
        if held is None or self.release_pending or track_id!=held.track_id or container_id not in self.names:return False
        if not .025<=clearance_m<=.08 or not .010<=drop_gap_m<=.024:return False
        container=self._track(container_id)
        carried=self._carried()
        if container is None or carried is None:
            reason="container lost before placement" if container is None else "payload not re-observed before placement"
            self._placement_event(track_id,"tracking",reason,unread=("reserve_slot","clearance_m","drop_gap_m"))
            return self._gap(held.query,reason,"S4",track_id)
        box=self._container(container_id,container,track_id);occupied=self._occupied(avoid)
        if box is None or occupied is None:
            cause = "container geometry unavailable" if box is None else "previously placed payload unavailable"
            self._placement_event(track_id,"container_geometry",cause,reached=("container_geometry",),
                                  unread=("reserve_slot","clearance_m","drop_gap_m"),container_id=container_id)
            return self._gap(held.query,cause,"S4",track_id,[container])
        _, counts=box.candidate_sites(held.radius,occupied)
        self._placement_event(track_id,"landing_sites","checked observed payload footprint",
                              reached=("container_geometry","reserve_slot"),unread=("clearance_m","drop_gap_m"),
                              radius_m=held.radius,container_id=container_id,counts=counts)
        xy=box.spot(held.radius,occupied,reserve_slot=reserve_slot)
        if xy is None and box.strict:
            box=self._survey_basket(container_id,container,carried,avoid)
            container=self._track(container_id);carried=self._carried();occupied=self._occupied(avoid)
            if box is not None and container is not None and carried is not None and occupied is not None:
                xy=box.spot(held.radius,occupied,reserve_slot=reserve_slot)
        if xy is None:return self._gap(held.query,"no container position fits the observed object footprint","S4",
                                        track_id,[container] if container else [],{"radius_m":held.radius})
        start=measured_pose(self.obs)
        transit_z=max(start[2,3],box.rim_z+held.below[1]+clearance_m)
        over=start.copy()
        over[:2,3]=xy-held.offset[:2];over[2,3]=transit_z
        payload=(held.offset[:2],held.radius,held.below[1],held.above)
        if start[2,3]<transit_z-.015:
            if not self._move(translated(start,np.array([0.,0.,transit_z-start[2,3]])),[carried],payload,
                              (container_id,*avoid),phase="carry_up",focus=track_id):return False
            carried=self._carried()
            if carried is None:return self._gap(held.query,"payload tracking lost after upward carry","S4",track_id)
        if held.kind=="can" and held.reference_rotation is not None and isinstance(self.ik,PandaIK) and box.strict:
            aligned=self._align_can(held,box,xy,occupied,container,carried,avoid,transit_z,drop_gap_m,reserve_slot)
            if aligned is None:
                return self._gap(held.query,"no measured can orientation permits insertion and full jaw opening","S4",track_id)
            xy,over,drop_gap_m,payload=aligned
        if not self._carry_across(over,carried,payload,(container_id,*avoid)):
            carried=self._carried()
            if carried is None:
                return self._gap(held.query,"payload tracking lost before an alternate carrying route","S4",track_id)
            if not self._checked_route(over,carried,payload,(container_id,*avoid),phase="carry_route",focus=track_id):
                return self._gap(held.query,"all checked carrying routes blocked","S4",track_id)
        carried=self._carried();container=self._track(container_id)
        if carried is None or container is None:
            return self._gap(held.query,"payload or container no longer observed after horizontal carry","S4",track_id)
        box=self._container(container_id,container,track_id)
        if box is None or box.support_z is None or box.margin(xy)<held.radius+.002:
            return self._gap(held.query,"container registration or landing margin lost after carry","S4",track_id)
        goal=over.copy()
        cloud=self._motion_cloud([carried])
        neighbors=[self._track(t) for t in avoid]
        if any(v is None for v in neighbors):return False
        protected=np.vstack([points(container),*(points(v) for v in neighbors)])
        heights=box.support_interval(xy)
        if heights is None:return self._gap(held.query,"local landing support lost after carry","S4",track_id)
        for gap_m in np.unique(np.r_[np.arange(drop_gap_m,.024,.002),.024]):
            goal[2,3]=heights[1]+sum(held.below)/2+gap_m
            if (gap_m+(held.below[1]-held.below[0])/2<=.04 and self._opening_clear(carried,container,goal,neighbors)
                    and all(self._ok_path(goal,cloud,payload,protected=protected))):break
        else:
            return self._gap(held.query,"no measured collision-free descent and jaw sweep in the allowed release interval",
                             "S4",track_id,[container])
        # Keep the complete container in the depth collision cloud, including its rim.
        # The lower target retains clearance from the observed interior support.
        arrived=self._move(goal,[carried],payload,protected_ids=(container_id,*avoid))
        carried=self._carried();container=self._track(container_id)
        live_box=self._container(container_id,container,track_id)
        safe,gap=release_gate(held,carried,live_box,goal,self.obs)
        neighbors=[self._track(t) for t in avoid]
        clear=self._opening_clear(carried,container,neighbors=neighbors) if arrived and safe and all(v is not None for v in neighbors) else None
        wrist=self._check_wrist(held.query,carried) if clear else None
        if clear and wrist is not True:self.hold_verified=False
        safe=bool(safe and clear and wrist is True)
        self._event("delivery",held.query,track_id,container_id=container_id,
                    object_xy=position(carried)[:2] if carried else None,
                    container_hull_xy=live_box.hull if live_box else None,
                    eef_xyz=self.obs["eef_pos"],goal_xyz=goal[:3,3],
                    object_radius_m=held.radius,
                    container_margin_m=live_box.margin(position(carried)[:2]) if live_box and carried else None,
                    object_boundary_margin_q03_m=np.quantile(live_box.margin(points(carried)[:,:2]),.03) if live_box and carried else None,
                    bottom_gap_interval_m=gap,opening_path_clear=clear,wrist_before_open=wrist,safe_to_open=safe and arrived)
        if not arrived or not safe:return False
        last_obj=position(carried);initial_opening=opening(self.obs)
        release_pose=measured_pose(self.obs)
        release_eef=release_pose[:3,3].copy()
        if not self._jaw(False):return False
        detached=self._await_payload_open(initial_opening,release_pose,track_id,container_id,avoid)
        self.held=None
        self.hold_verified=False
        self._event("release",held.query,track_id,grasp_confirmed=True,
                    target_residual_m=residual(goal,self.obs)[0],jaws_opened=detached,container_id=container_id,
                    opening_before_m=initial_opening,opening_after_m=opening(self.obs))
        self.release_pending=track_id
        if not detached:
            return self._gap(held.query,"opening command sent, jaw separation unconfirmed","S5",track_id)
        placement=Placement(container_id,held.radius,last_obj,release_eef,int(self.obs["step"]))
        self.placed[track_id]=placement
        obj=self._track(track_id,expected=last_obj);container=self._track(container_id)
        post_box=self._container(container_id,container,track_id)
        if obj is not None and post_box is not None and post_box.support_z is not None:placement.observe_support(obj,post_box,placement.release_step)
        retreat=translated(measured_pose(self.obs),np.array([0.,0.,.08 if placement.samples else .04]))
        # During retreat the deposited object is an obstacle. The currently observed
        # finger/hand geometry is removed by the common swept-volume checker.
        if not self._move(retreat,protected_ids=(container_id,*avoid,track_id)):return False
        if self.in_container(track_id,container_id):return True
        # The first post-open frame can catch a falling can. A measured, separate
        # frame resting on the floor may now be verified after a second short retreat.
        if (self.max_turns-self.turns<2 or len(placement.samples)!=1
                or placement.samples[-1]["step"]!=int(self.obs["step"]) or opening(self.obs)<.066
                or self.obs["eef_pos"][2]-release_eef[2]<.025 or placement.samples[-1]["xyz"][2]-last_obj[2]>.012):
            return False
        retreat=translated(measured_pose(self.obs),np.array([0.,0.,.04]))
        return self._move(retreat,protected_ids=(container_id,*avoid,track_id)) and self.in_container(track_id,container_id)

    def in_container(self,track_id,container_id):
        placement=self.placed.get(track_id)
        if placement is None or placement.container_id!=container_id:return False
        radius,last,release_eef,release_step=placement.radius,placement.release_object,placement.release_eef,placement.release_step
        obj=self._track(track_id,expected=last);container=self._track(container_id)
        box=self._container(container_id,container,track_id)
        if obj is None or box is None or box.support_z is None:
            placement.samples.clear()
            return self._gap(self.names[track_id],"released object or container is no longer measurable","S5",track_id)
        row=placement.observe_support(obj,box,int(self.obs["step"]))
        p=row["xyz"];interval=row["bottom_interval"];bottom=interval[1]-.004
        eef=np.asarray(self.obs["eef_pos"])
        withdrawn=(int(self.obs["step"])>release_step and eef[2]-release_eef[2]>=.025
                   and p[2]-last[2]<=.012 and opening(self.obs)>=.066)
        samples=placement.samples
        stable=(len(samples)==2 and samples[0]["step"]<samples[1]["step"]
                and np.linalg.norm(samples[0]["xyz"][:2]-p[:2])<=.014 and abs(samples[0]["xyz"][2]-p[2])<=.010
                and abs(samples[0]["support_z"]-row["support_z"])<=.008)
        settled=bool(stable and withdrawn and np.linalg.norm(p-eef)>=.03)
        self._event("settled",self.names[track_id],track_id,container_id=container_id,object_xyz=p,
                    container_hull_xy=box.hull,container_z_range=[row["support_z"],box.rim_z],
                    object_bottom_z=bottom,object_bottom_interval_z=interval,container_support_z=row["support_z"],
                    object_radius_m=radius,container_margin_m=box.margin(p[:2]),
                    object_boundary_margin_q03_m=np.quantile(box.margin(points(obj)[:,:2]),.03),visible_settled=settled,
                    container_rim_z=box.rim_z,retreat_eef_xyz=eef,same_id=True,released=True,
                    local_support_visible=row["local_floor"],prior_support_sample=samples[0] if len(samples)==2 else None,
                    release_eef_xyz=release_eef,release_object_xyz=last,release_step=release_step,
                    gripper_opening_m=opening(self.obs))
        if settled and self.release_pending==track_id:self.release_pending=None
        return settled

    def _registered_drawer(self, scene, *, allow_lower_occlusion=False, next_pull=None):
        if self.drawer_template is None or not isinstance(self.ik,PandaIK):
            return None
        original,model,cabinet_id=self.drawer_template
        step=int(self.obs["step"])
        info={"original_cabinet_id":cabinet_id,"middle_depth_search":bool(allow_lower_occlusion)}
        handles=self._instances(scene,"drawer handle");cabinets=self._instances(scene,"cabinet")
        if (scene.get("view")!="agentview" or scene.get("step")!=step or
                any(v.get("source_camera")!="agentview" or v.get("source_step")!=step for v in (*handles,*cabinets))):
            self._event("drawer_observation","middle drawer handle",model.handle["id"],verified=False,
                        reason="cabinet and handle proposals must belong to the current fixed-camera frame")
            return None
        cached=self.self_depth_cache
        if cached is None or cached[0]!=step:
            shape=np.asarray(self.obs["depth"]["agentview"]).squeeze().shape
            cached=self.self_depth_cache=(step,public_panda_surface(shape).render(self.obs),None,None)
        cabinet=geometry.registered_cabinet(cabinets,model,self.obs,cached[1],info)
        result=None
        if cabinet is not None:
            result=geometry.registered_drawer(handles,cabinet,original,model,self.obs,cached[1],
                                              allow_lower_occlusion=allow_lower_occlusion,
                                              depth_middle=allow_lower_occlusion,diagnostics=info)
        elif (next_pull is not None and allow_lower_occlusion and self.grip>0 and self.pending is not None
                and self.pending.drawer is model and self.pending.track_id==model.handle["id"]
                and self.pending.cabinet_id==cabinet_id and self.pending.measured_drawer_pulls>=2):
            def check_next(target):
                return self._ok_path(next_pull,self._motion_cloud([target]))
            result=geometry.registered_nested_drawer(handles,cabinets,original,model,self.obs,cached[1],check_next,info)
        self._event("drawer_observation","middle drawer handle",model.handle["id"],
                    verified=result is not None,**info)
        return result

    def _drawer_release_witness(self,current,model,*,recovery=False,empty_outside=False,operation="before_open"):
        """Check the actual contents of the measured finger gap before commanding open."""
        empty_only=False
        if isinstance(self.ik,PandaIK):
            step=int(self.obs["step"]);cached=self.self_depth_cache
            if current.get("source_step")!=step or cached is None or cached[0]!=step:
                ok,proof=False,{"reason":"the handle or robot surface belongs to another step"}
            else:
                pose=measured_pose(self.obs);pad=self.cal.pad_center(pose,self.obs["gripper_qpos"])
                ok,proof=geometry.drawer_pad_witness(self.obs,cached[1],pose,pad,model.handle,current)
            if (not ok and recovery and empty_outside and proof.get("unexplained_pad_pixels")==0
                    and proof.get("observed_gap_pixels")==0):
                empty_only=True
                ok=True
        else:
            ok,proof=True,{}
        if ok and (recovery or not isinstance(self.ik,PandaIK)):
            wrist=self._scene("wrist",("drawer handle","gripper finger","can","carton","bowl"))
            geo={"instances":wrist["instances"],"labels":{}}
            rival=any(wrist_confirmation(geo,self.obs,q) is not False for q in ("can","carton","bowl")
                      if any(matches(v,q) for v in geo["instances"]))
            target=wrist_confirmation(geo,self.obs,"drawer handle")
            ok=not rival and (target is False if empty_only else target is True)
            proof.update(wrist_handle_between=target,rival_at_fingers=bool(rival),
                         reason="wrist corroborates the measured jaw contents" if ok else
                                "wrist cannot exclude a different object in the finger gap")
        self._event("drawer_observation","middle drawer handle",model.handle["id"],operation=operation,
                    verified=bool(ok),**proof)
        return bool(ok)

    def _await_drawer_open(self,tid,held_opening,release_pose,still_at_handle):
        """Hold this exact measured pose while the already-opening fingers finish travelling."""
        threshold=max(.066,held_opening+.002)
        previous=held_opening
        for attempt in range(3):
            obs=self.obs;step=int(obs["step"]);width=opening(obs)
            pos_error,angle_error=residual(release_pose,obs)
            stable=pos_error<=.009 and angle_error<=ROT_TOL
            self._event("drawer_observation","middle drawer handle",tid,operation="opening_in_place",
                        verified=bool(stable and threshold<=width<=.095),opening_m=width,required_opening_m=threshold,
                        pose_drift_m=pos_error,orientation_drift_rad=angle_error,hold_count=attempt)
            if self.grip>=0 or not stable or not np.isfinite(width) or width>.095:return False
            if width>=threshold:return True
            if (attempt==2 or width<=previous+.001 or self.max_turns-self.turns<3 or not self._available()
                    or not still_at_handle()):
                return False
            # RobotCodeAPI.move_to advances the public clock. This command preserves the
            # current position, orientation and existing open command, with no withdrawal.
            pose=measured_pose(obs);r=Rotation.from_matrix(pose[:3,:3]).as_rotvec()
            self.turns+=1
            self.api.move_to(*pose[:3,3].tolist(),rx=float(r[0]),ry=float(r[1]),rz=float(r[2]),gripper=-1)
            if int(self.obs["step"])<=step:return False
            previous=width
        return False

    def _alternative_drawer_contact(self,model,goal,item):
        """Search the visible bar for a supported grip when the centre pose fails IK."""
        base=item["registered_center"];axis=model.bar;surface=points(item)
        rest=(points(model.handle)-center(model.handle))@axis
        low,high=np.quantile(rest,[.05,.95])
        cloud=self._motion_cloud([item])
        for shift in (.016,-.016,.024,-.024):
            if not low+.006<=shift<=high-.006:continue
            delta=surface-(base+shift*axis)
            patch=surface[(abs(delta@axis)<.008)&(abs(delta@model.outward)<.020)&(abs(delta[:,2])<.012)]
            if len(patch)<12 or np.ptp(patch[:,2])<.003 or np.ptp(patch@model.outward)<.003:continue
            pose=translated(goal,base-center(model.handle)+shift*axis)
            if all(self._ok_path(pose,cloud)):
                return pose,{"offset_on_bar_m":float(shift),"support_pixels":len(patch)}
        return None

    def _drawer_fingers_clear(self,model,target):
        """Check that the two measured pads leave space on both sides of the attached handle."""
        obs=self.obs;pose=measured_pose(obs);q=obs["gripper_qpos"]
        pad=self.cal.pad_center(pose,q);half=opening(obs)/2-.0005
        middle=target.get("registered_center",center(target))
        original=points(model.handle)+middle-center(model.handle)
        distances=[];counts=[]
        for surface in (original,points(target)):
            local=(surface-pad)@pose[:3,:3]
            at_pads=local[(abs(local[:,0])<.014)&(abs(local[:,2])<.014)]
            counts.append(len(at_pads))
            distances.append(float(half-np.max(abs(at_pads[:,1]))) if len(at_pads)>=3 else None)
        clear=.066<=opening(obs)<=.095 and all(d is not None and d>=.003 for d in distances)
        self._event("drawer_observation","middle drawer handle",model.handle["id"],operation="verify_disengagement",
                    verified=bool(clear),pad_band_points=counts,clearance_m=distances,opening_m=opening(obs))
        return clear

    def open_drawer(self, approach_m=.052, trial_m=.016, travel_m=.180, pull_steps=None):
        if self.held is not None or self.release_pending:return False
        if pull_steps is None:
            pull_steps=4 if travel_m<=.150 else 5 if travel_m<=.180 else 6
        if (type(pull_steps) is not int or not 3<=pull_steps<=6 or not .035<=approach_m<=.075
                or not .012<=trial_m<=.025 or not .09<=travel_m<=.20):return False
        if self.pending is not None and not self._recover_pending():return False
        if self.grip>0:return False
        scene=self._scene()
        handles=self._instances(scene,"drawer handle")
        cabinets=self._instances(scene,"cabinet")
        if handles and cabinets and self.drawer_reference is None and (self.ik is None or isinstance(self.ik,PandaIK)):
            step=int(self.obs["step"])
            if scene.get("step")!=step or scene.get("view")!="agentview":
                return self._gap("middle drawer handle","cannot build a reference from a stale fixed camera","S1")
            shape=np.asarray(self.obs["depth"]["agentview"]).squeeze().shape
            robot=public_panda_surface(shape).render(self.obs)
            self.self_depth_cache=(step,robot,None,None)
            handles=geometry.drawer_reference_patches(handles,self.obs,robot)
            cabinets=geometry.drawer_reference_patches(cabinets,self.obs,robot)
        fits=[(cab,fit) for cab in cabinets if (fit:=drawer_geometry(handles,cab)) is not None]
        if len(fits)!=1:
            return self._gap("middle drawer handle","three separate handles and one supported front plane required",
                             "S1",candidates=handles+cabinets,evidence={"handles":len(handles),"cabinets":len(cabinets),
                                                                       "front_fits":len(fits)})
        cabinet,model=fits[0];handle=model.handle;tid=handle["id"];query="middle drawer handle"
        anchors=tuple(next(center(v).copy() for v in handles if v["id"]==a) for a in model.anchors)
        key=(cabinet["id"],tid,*model.anchors)
        if self.drawer_reference is None:
            self.drawer_reference=(key,anchors,model.outward.copy(),model.front_point.copy())
            by_id={h["id"]:h for h in handles}
            self.drawer_template=([by_id[model.anchors[0]],handle,by_id[model.anchors[1]]],model,cabinet["id"])
        prior,fixed,axis,plane=self.drawer_reference
        def compatible(fit,positions):
            return (np.dot(fit.outward,axis)>=.98 and abs((fit.front_point-plane)@axis)<=.012
                    and all(np.linalg.norm(v-f)<=.012 for v,f in zip(positions,fixed)))
        if prior!=key or not compatible(model,anchors):
            return self._gap(query,"cabinet front or fixed handle reference changed","S1",tid,handles)
        extension=float((center(handle)-model.reference)@axis)
        remaining=travel_m-extension
        # The group's rollout stops calling policy.act after the last macro token.
        # Leave room for the worker to receive its final measured pull/retreat frame.
        count=min(pull_steps,self.max_turns-self.turns-6)
        if remaining<.016 or count<(2 if extension>=.015 else 3):
            return self._gap(query,"insufficient measured travel or macro actions for a witnessed pull and release","S3",tid)
        if (remaining-min(trial_m+POS_TOL,remaining/2))/(count-1)>.050:
            return self._gap(query,"not enough bounded pull segments for this requested travel","S3",tid)
        self._remember(query,handle,[v["id"] for v in handles],"height rank and front plane",
                       {"other_handle_ids":list(model.anchors),"anchor_queries":["lower drawer handle","upper drawer handle"],
                        "anchor_centers":[next(center(v) for v in handles if v["id"]==a) for a in model.anchors],
                        "behind_front_fragments":geometry.drawer_fragments(handles,model),
                        "outward_unit":axis,
                        "front_plane_point":model.front_point,"cabinet_id":cabinet["id"]})
        aligned=center(handle)
        close=np.cross(model.bar,-model.outward)
        goal=self.cal.pose_at(aligned,-model.outward,close,self.obs["eef_quat"],self.obs["gripper_qpos"])
        pre=translated(goal,approach_m*model.outward)
        if not self._move(pre):return False
        scene=self._scene()
        current=self._track(tid,scene,expected=position(handle))
        if current is None:return False
        if not self._move(goal,[current]):
            # The middle of a real bar can be unreachable in the current arm configuration.
            # Only try a nearby target that still belongs to the registered, visible bar.
            if isinstance(self.ik,PandaIK) and self._path_reason=="inverse kinematics rejected endpoint":
                reg=self._registered_drawer(self._scene())
                current=reg[0][1] if reg is not None else None
                alternative=self._alternative_drawer_contact(model,goal,current) if current is not None else None
            else:alternative=None
            if alternative is None:
                self._contact_event(tid,goal);return False
            goal,proof=alternative
            self._event("drawer_observation",query,tid,operation="alternative_contact",verified=True,**proof)
            if not self._move(goal,[current]):
                self._contact_event(tid,goal);return False
            actual=self._registered_drawer(self._scene())
            if actual is None or not self._drawer_release_witness(actual[0][1],model,operation="before_alternative_close"):
                return self._gap(query,"the reached alternative lacks current handle surface between the open pads","S2",tid)
            current=actual[0][1]
        self._contact_event(tid,goal)
        before_opening=opening(self.obs)
        source=current.get("registered_center",center(current))
        pending=PendingGrip(tid,query,measured_pose(self.obs),source.copy(),cabinet_id=cabinet["id"],
                            drawer=model,anchors=anchors)
        if not self._close_for(pending):return False
        ok=self._pull_drawer(tid,query,cabinet,model,axis,compatible,before_opening,trial_m,travel_m,count)
        if not ok and self.pending is not None:
            self._recover_pending()
        return ok

    def _pull_drawer(self,tid,query,cabinet,model,axis,compatible,before_opening,trial_m,travel_m,count):
        closed=opening(self.obs)
        if not .0015<closed<before_opening-.001:return False
        path=[];hands=[];steps=[];landmarks=[];middles=[];planes=[];gaps=[];occlusions=[]
        cabinet_id=cabinet["id"]

        def measure(store=True,next_pull=None):
            scene=self._scene()
            cabs=[v for v in self._instances(scene,"cabinet") if v["id"]==cabinet_id]
            hs=self._instances(scene,"drawer handle")
            # A later command exists only between pulling substeps, never at initial
            # recognition, recovery, the release gate, the open hold, or withdrawal.
            continuous=(store and next_pull is not None and len(path)>=3
                        and (path[-1]-path[0])@axis>=.015 and .0015<opening(self.obs)<.079
                        and abs(opening(self.obs)-closed)<=.012)
            registered=self._registered_drawer(scene,allow_lower_occlusion=len(path)>=2,
                                               next_pull=next_pull if continuous else None)
            occlusion=None
            if registered is not None:
                (low,target,high),front=registered
                anchors=[None if low is None else low["registered_center"],high["registered_center"]]
                if abs((front-model.front_point)@axis)>.012:return None
                if low is None:
                    occlusion=target.get("lower_occlusion")
                    if not occlusion or np.linalg.norm(anchors[1]-self.drawer_reference[1][1])>.012:return None
                elif not compatible(model,anchors):return None
                middle=target["registered_center"]
            else:
                if isinstance(self.ik,PandaIK):
                    return None  # Never bypass rejected fixed-front or raw-depth evidence with a mask ID.
                fit=drawer_geometry(hs,cabs[0]) if len(cabs)==1 else None
                if fit is None or fit.handle["id"]!=tid or fit.anchors!=model.anchors:return None
                found={v["id"]:v for v in hs if center(v) is not None}
                if any(key not in found for key in (*model.anchors,tid)):return None
                anchors=[center(found[key]) for key in model.anchors]
                if not compatible(fit,anchors):return None
                target=found[tid];middle=center(target);front=fit.front_point
            reference_low,reference_high=self.drawer_reference[1]
            lower_level=reference_low[2] if anchors[0] is None else anchors[0][2]
            if not lower_level+.012<middle[2]<anchors[1][2]-.012:return None
            if anchors[0] is None:
                # Keep the original coordinate origin, measuring movement relative
                # to the visible upper anchor. The missing lower observation stays null.
                rel=middle-anchors[1]+(reference_high-reference_low)/2
            else:
                rel=middle-(anchors[0]+anchors[1])/2
            if path:
                diff=rel-path[0];along=diff@axis
                if np.linalg.norm(diff-along*axis)>.016:return None
                if steps[-1]>=int(self.obs["step"]):return None
            if not store:
                return target if path and np.linalg.norm(rel-path[-1])<=.010 else None
            path.append(rel);hands.append(np.asarray(self.obs["eef_pos"]));steps.append(int(self.obs["step"]))
            landmarks.append(anchors);middles.append(middle);planes.append(front);gaps.append(opening(self.obs));occlusions.append(occlusion)
            return target

        def event(kind,release_index=None):
            self._event(kind,query,tid,handle_id=tid,cabinet_id=cabinet_id,
                        outward_unit=axis,relative_xyz=path,eef_positions=hands,steps=steps,released=release_index is not None,
                        anchor_ids=model.anchors,anchors_xyz=landmarks,handle_xyz=middles,front_plane_points=planes,
                        jaw_openings=gaps,post_release_index=release_index,lower_occlusion_observations=occlusions)

        live=measure()
        if live is None:return self._gap(query,"insufficient measured handle or fixed cabinet anchors after closure","S3",tid)
        grip_pose=measured_pose(self.obs)
        remaining=travel_m-float(path[0]@axis)
        count=min(count,self.max_turns-self.turns-3)
        if count<2 or remaining<.016:return False
        # The command can stop one public position tolerance short. trial_m is
        # the desired measured trial motion, while the same reference still requests 16 mm.
        trial=min(trial_m+POS_TOL,remaining/2)
        if (remaining-trial)/(count-1)>.050:return False
        planned=[translated(grip_pose,s*axis) for s in np.linspace(trial,remaining,count)]
        for i,target in enumerate(planned):
            # Ignore only the target handle during intentional contact. The cabinet front,
            # other handles and public scene are still included in the swept hand test.
            if not self._move(target,[live]):return False
            live=measure(next_pull=planned[i+1] if i+1<len(planned) else None)
            if live is None:return self._gap(query,"current middle handle or stationary cabinet reference unverified","S3",tid)
            distances=np.array(path)@axis
            moved=distances[-1]-distances[0]
            event("drawer_motion")
            hand_translation=hands[-1]-hands[0]
            hand_along=float(hand_translation@axis)
            if (.0015>=gaps[-1] or abs(gaps[-1]-closed)>.012 or hand_along<.004 or moved<max(.004,.50*hand_along)
                    or distances[-1]-distances[-2]<.003 or np.any(np.diff(distances)<-.003)
                    or np.linalg.norm((path[-1]-path[0])-hand_translation)>.016):
                return self._gap(query,"jaw opening or measured handle motion disagrees with the pull","S3",tid,
                                 evidence={"handle_travel_m":moved,"hand_travel_m":hand_along,"opening_m":gaps[-1]})
            self.pending.measured_drawer_pulls+=1
        if distances[-1]<max(.08,travel_m-.012) or moved<.015:
            return self._gap(query,"measured drawer extension is below the release target","S4",tid)
        if not self._drawer_release_witness(live,model):return False
        release_pose=measured_pose(self.obs)
        if not self._jaw(False):return False
        if not self._await_drawer_open(tid,closed,release_pose,lambda:measure(store=False) is not None):
            return self._gap(query,"post-release fingers have not opened at a verified stationary handle","S5",tid)
        released_handle=measure()
        if released_handle is None or not self._drawer_fingers_clear(model,released_handle):
            return self._gap(query,"opened jaws; post-release handle or clearance at the two pads unverified","S5",tid)
        self.pending=None
        release_index=len(path)-1
        if not self._move(translated(measured_pose(self.obs),.045*axis)):return False
        if measure() is None:return self._gap(query,"retreated; post-release handle measurement unavailable","S5",tid)
        event("drawer_settled",release_index)
        return bool(path[-1]@axis>=.08 and max(np.linalg.norm(p-path[release_index-1]) for p in path[release_index:])<=.010
                    and (hands[-1]-hands[release_index])@axis>=.020)



