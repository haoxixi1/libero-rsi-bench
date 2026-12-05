"""Public RGB-D relation grounding, active observation and measured rim grasp choices."""
from itertools import product

import numpy as np
from attached_bowl_v5 import associated, first_obstacles, source_frame

try:
    import skills_v2 as base
    from providers.vision_geometry import RAMEKIN_TERMS
except ModuleNotFoundError as exc:
    if exc.name != "skills_v2":
        raise
    from agent_rsi_v3 import skills_v2 as base
    from agent_rsi_v3.providers.vision_geometry import RAMEKIN_TERMS


SPATIAL_TERMS = {"black bowl", "plate", "bowl", "ramekin"}
INSPECTION_TERMS = SPATIAL_TERMS | {"can", "carton", "basket", "drawer handle", "cabinet"}


def _role_match(obj, query):
    terms = RAMEKIN_TERMS if query == "ramekin" else (query,)
    return any(base.matches(obj, word) for word in terms)


def _same_surface(a, b):
    if a["id"] == b["id"]:
        return True
    x, y = base.geometry.mask(a), base.geometry.mask(b)
    if x is not None and y is not None and x.shape == y.shape:
        return np.count_nonzero(x & y) >= .72 * max(1, np.count_nonzero(x | y))
    return np.linalg.norm(base.center(a) - base.center(b)) < .006


def _role_score(obj, query, labels, corroborated):
    # Consolidated SAM score belongs to the winning mask, not necessarily every alias.
    score = float(obj["score"]) if obj.get("label") == query else .8 * float(obj["score"])
    if query == "ramekin" and obj.get("label") in RAMEKIN_TERMS:
        score = float(obj["score"])
    if labels.get(query, {}).get("id") == obj["id"] and labels[query].get("status") == "accepted":
        score += .2
    if (obj["id"], query) in corroborated:
        score += .25
    return min(score, 1.25)


def _width_interval(obj):
    xy=base.points(obj)[:,:2]
    if len(xy)<12:
        return None
    direction=np.linalg.eigh(np.cov(xy,rowvar=False))[1][:,-1]
    lo,inner_lo,inner_hi,hi=np.quantile(xy@direction,[.01,.05,.95,.99])
    return float(inner_hi-inner_lo),float(hi-lo)


def _reference_proof(ref,plate,items,corroborated):
    """Do not infer the identity of an anchor from the target being between it and the plate."""
    if (ref["id"],"ramekin") in corroborated:
        return dict(confirmed=True,method="independent_specific_wrist_mask_and_depth")
    alternatives=[o for o in items if (_role_match(o,"bowl") or _role_match(o,"black bowl")) and
                  not _same_surface(o,plate) and not _same_surface(o,ref)]
    width=_width_interval(ref)
    widths={o["id"]:_width_interval(o) for o in alternatives}
    conflict=_role_match(ref,"black bowl")
    # Preserve uncertainty when a hand occludes the real reference and the only
    # remaining visible hypotheses say both 'black bowl' and 'small bowl'.
    specific=[o for o in items if _role_match(o,"ramekin") and not _role_match(o,"black bowl")
              and not _same_surface(o,plate)]
    all_shared=not specific
    distinct=bool(width and widths and all(w is not None and width[1]*1.10<w[0] for w in widths.values()))
    return dict(confirmed=distinct and not (all_shared and conflict and len(alternatives)<2),
                method="separate_small_metric_footprint" if distinct else "no_separate_small_metric_footprint",
                conflicting_black_bowl_label=conflict,distinct_width=distinct,
                all_visible_references_have_conflicting_label=all_shared,
                measured_width_range_m=width,alternative_widths_m=widths)


def between_report(scene, target_query, first_query, second_query, corroborated=()):
    """Return ranked *joint* role assignments, never publish IDs for an unresolved tie."""
    roles = (target_query, first_query, second_query)
    report = dict(status="unavailable", target_id=None, first_id=None, second_id=None,
                  margin=None, candidates=[])
    if len(set(roles)) != 3 or not set(roles) <= SPATIAL_TERMS:
        return report
    items = [o for o in scene["instances"] if len(base.points(o)) >= 12]
    groups = [[o for o in items if _role_match(o, q)] for q in roles]
    labels = scene.get("labels", {})
    ranked = []
    proofs = {}
    for target, first, second in product(*groups):
        triple = (target, first, second)
        if any(_same_surface(a, b) for a, b in ((target,first),(target,second),(first,second))):
            continue
        if base.between_objects([target], first, second) is None:
            continue
        a, b, t = (base.center(o)[:2] for o in (first, second, target))
        axis = b-a
        along = float((t-a) @ axis / (axis @ axis))
        across = float(np.linalg.norm(t-a-along*axis)/np.linalg.norm(axis))
        scores = [_role_score(o,q,labels,corroborated) for o,q in zip(triple,roles)]
        refs=dict(zip(roles,triple))
        proof=None
        if "ramekin" in refs and "plate" in refs:
            pair=(refs["ramekin"]["id"],refs["plate"]["id"])
            if pair not in proofs:
                proofs[pair]=_reference_proof(refs["ramekin"],refs["plate"],items,corroborated)
            proof=proofs[pair]
        # Use position anywhere strictly between the anchors, avoiding a midpoint assumption.
        score = float(np.mean(scores) - .35*across)
        ranked.append(dict(target_id=target["id"], first_id=first["id"], second_id=second["id"],
                           score=score, role_scores=scores, along_fraction=along, lateral_fraction=across,
                           reference_evidence=proof))
    def supported(row):
        proof=row["reference_evidence"]
        return proof is None or proof["confirmed"]
    ranked.sort(key=lambda row:(not supported(row),-row["score"]))
    report["candidates"] = ranked[:3]
    if not ranked:
        return report
    best = ranked[0]
    margin = best["score"]-ranked[1]["score"] if len(ranked)>1 and supported(best)==supported(ranked[1]) else None
    report["margin"] = margin
    accepted = supported(best) and min(best["role_scores"]) >= .35 and best["score"] >= .51 and (margin is None or margin >= .045)
    report["status"] = "accepted" if accepted else "ambiguous"
    if accepted:
        report.update({key: best[key] for key in ("target_id","first_id","second_id")})
    return report


def rim_contacts(surface, eef, floor=None):
    """Sample independent thin wall patches around the observed lip at a locally supported depth."""
    if len(surface) < 32:
        return []
    low, high = np.quantile(surface[:,:2], [.02,.98],axis=0)
    middle = (low+high)/2
    vectors = surface[:,:2]-middle
    radial = np.linalg.norm(vectors,axis=1)
    angles = np.arctan2(vectors[:,1],vectors[:,0])
    lip = np.quantile(surface[:,2],.88)
    upper = (surface[:,2] >= lip-.005) & (radial >= .018)
    options = []
    for i in range(12):
        angle = i*np.pi/6
        near = np.cos(angles-angle) >= np.cos(np.pi/12)
        edge = surface[upper & near]
        if len(edge)<3:
            continue
        top = np.quantile(edge[:,2],.90)
        distance = np.linalg.norm(edge[:,:2]-middle,axis=1)
        anchor = np.median(edge[distance >= np.median(distance)],axis=0)
        direction = anchor[:2]-middle
        direction /= np.linalg.norm(direction)
        near_anchor = np.linalg.norm(surface[:,:2]-anchor[:2],axis=1)<.012
        wall = surface[near_anchor & (surface[:,2]>=top-.022) & (surface[:,2]<=top+.003)]
        if len(wall)<6:
            continue
        # A lower insertion must have actual wall samples at its height. No extrapolation below a lip.
        for depth in (.018,.014,.010,.006):
            z = top-depth
            # 8 mm fingertip half-height plus the unchanged 12 mm positioning tolerance.
            if floor is not None and z-floor<=.020:
                continue
            band = wall[np.abs(wall[:,2]-z)<=.003]
            if len(band)<3:
                continue
            span = float(np.ptp(wall[:,:2] @ direction))
            if not 0 < span <= .022:
                continue
            contact = np.r_[np.median(band[:,:2],axis=0),z]
            options.append((contact,np.r_[direction,0.],span))
            break
    return sorted(options,key=lambda x: np.linalg.norm(x[0][:2]-eef[:2]))


class BowlSkillsMixin:
    def _ok_path(self,pose,cloud,payload=None,start=None,protected=None,inflation=.002,contact=None,pre_target=None):
        check=super()._ok_path(pose,cloud,payload,start,protected,inflation,contact,pre_target)
        if (check!=(True,False) or payload is None or not self.held or self.held.kind!="rim"
                or not isinstance(self.ik,base.PandaIK) or self.self_depth_cache is None
                or getattr(self,"_v5_rim_block_step",None)==self.obs["step"]):
            return check
        self._v5_rim_block_step=self.obs["step"]
        initial=base.measured_pose(self.obs) if start is None else start
        jaw=base.opening(self.obs)
        raw=cloud[~base.self_matches(self.obs,cloud,self.self_depth_cache[1])]
        initial_external=raw[base.hand_volume(raw,initial,self.cal,jaw,.003)]
        guards=initial_external if protected is None else np.vstack((protected,initial_external))
        clean=self._attached_obstacles(raw,guards)
        clean=clean[~base.hand_volume(clean,initial,self.cal,jaw,.003)]
        frac,hits=first_obstacles(initial,pose,np.vstack((clean,guards)),self.cal,jaw,payload,inflation,base.geometry)
        k=np.asarray(self.obs["camera_intrinsics"]["agentview"]);t=np.asarray(self.obs["camera_extrinsics"]["agentview"])
        witness=[]
        for xyz,part in hits:
            q=(xyz-t[:3,3])@t[:3,:3]
            if q[2]<=0:continue
            uv=np.rint(q[:2]/q[2]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
            witness.append({"part":part,"xyz":xyz,"pixel_uv":uv})
        self._event("carry_obstacle_witness",self.held.query,self.held.track_id,fraction=frac,points=witness,
                    goal_xyz=pose[:3,3],start_xyz=initial[:3,3])
        return check

    def _attached_rim_cloud(self,cloud,obj,explicit=None):
        held=self.held
        if (held is None or held.kind!="rim" or not self.holding(held.track_id)
                or self.ids.get(held.track_id)!=obj.get("id") or abs(base.opening(self.obs)-held.contact_opening)>=.016):
            return cloud
        source=getattr(self,"_v5_pregrasp_surface",None)
        if source is None:return cloud
        others=self._scene()["instances"]
        protected={v for k,v in self.ids.items() if k!=held.track_id}
        removed=associated(cloud,self.obs,obj,others,protected,source,self.carry_surface_reference,
                           base.geometry,base.measured_pose(self.obs),explicit)
        if not removed.any():return cloud
        if getattr(self,"_v5_attach_log_step",None)!=self.obs["step"]:
            self._v5_attach_log_step=self.obs["step"]
            self._event("attached_rim_surface",held.query,held.track_id,source_step=source["step"],
                        count=int(removed.sum()),sample_xyz=cloud[removed][:4])
        return cloud[~removed]

    def _motion_cloud(self,ignored,*,contact_surface=False):
        cloud=super()._motion_cloud(ignored,contact_surface=contact_surface)
        if len(ignored)==1 and not contact_surface and self.held and self.held.kind=="rim":
            return self._attached_rim_cloud(cloud,ignored[0])
        return cloud

    def _attached_obstacles(self,cloud,protected=None):
        held=self.held
        if held and held.kind=="rim" and self.holding(held.track_id):
            obj=self._track(held.track_id)
            if obj is not None:return self._attached_rim_cloud(cloud,obj,protected)
        return super()._attached_obstacles(cloud,protected)

    def _event(self,kind,query="",track_id=None,**fields):
        if query=="black bowl" and kind in ("grip_observation","lift"):
            history=getattr(self,"_v5_rim_grip",None)
            if history is None or kind=="grip_observation":
                history=self._v5_rim_grip={"track_id":track_id}
            if history["track_id"]==track_id:
                history[kind]=dict(step=int(self.obs["step"]),**fields)
        return super()._event(kind,query,track_id,**fields)

    def _confirmed_observations(self,items):
        by_id={o["id"]:o for o in items}
        return [(ident,q) for (ident,q),xyz in getattr(self,"_v5_observed",{}).items()
                if ident in by_id and base.position(by_id[ident]) is not None
                and np.linalg.norm(base.position(by_id[ident])-xyz)<=.012]

    def locate(self,query,between=(),exclude=()):
        if query=="ramekin" and not between:
            scene=self._scene()
            items=[o for o in scene["instances"] if len(base.points(o))>=12]
            proposed=scene.get("labels",{}).get(query,{})
            ref=next((o for o in items if o["id"]==proposed.get("id") and o["id"] not in exclude),None)
            recorded_plate_ids={self.ids.get(k) for k,v in self.names.items() if v=="plate"}
            selected_plate=scene.get("labels",{}).get("plate",{}).get("id")
            plates=[o for o in items if _role_match(o,"plate") and
                    (o["id"] in recorded_plate_ids or o["id"]==selected_plate)]
            proof=None
            if ref is not None and len(plates)==1 and not _same_surface(ref,plates[0]):
                proof=_reference_proof(ref,plates[0],items,self._confirmed_observations(items))
            if not proof or not proof["confirmed"]:
                self._gap(query,"reference size or independent wrist identity unresolved; use joint candidates or a new view",
                          "S1",candidates=[ref] if ref else (),evidence=proof)
                return None
        return super().locate(query,between=between,exclude=exclude)

    def rank_between(self, target_query, first_query, second_query):
        scene = self._scene()
        by_id = {o["id"]:o for o in scene["instances"]}
        confirmed = self._confirmed_observations(scene["instances"])
        result = between_report(scene,target_query,first_query,second_query,confirmed)
        if result["status"]=="accepted":
            keys = ("target_id","first_id","second_id")
            triplet = [(q,result[k]) for q,k in zip((target_query,first_query,second_query),keys)]
            if any(self.names.get(ident,q)!=q for q,ident in triplet):
                result.update(status="ambiguous",target_id=None,first_id=None,second_id=None)
            else:
                proof=dict(roles=dict(triplet),margin=result["margin"],choice=result["candidates"][0])
                anchors=[result["first_id"],result["second_id"]]
                visible=[o for o in scene["instances"] if _role_match(o,target_query) and base.position(o) is not None]
                proof.update(anchors=anchors,anchor_queries=[first_query,second_query],
                             anchor_centers=[base.position(by_id[v]).tolist() for v in anchors],
                             candidate_centers={o["id"]:base.position(o).tolist() for o in visible})
                for q,ident in triplet:
                    candidates=[o["id"] for o in visible] if q==target_query else [ident]
                    self._remember(q,by_id[ident],candidates,"joint spatial relation",proof)
        self._event("joint_grounding",target_query,**result)
        return result

    def inspect_instance(self, candidate_id, query, side="auto"):
        def finish(status,reason):
            self._event("instance_inspection",query,candidate_id,status=status,reason=reason,side=side)
            return dict(status=status,reason=reason,candidate_id=candidate_id,query=query)
        if query not in INSPECTION_TERMS or side not in ("auto","left","right"):
            return finish("unavailable","unsupported concept or view")
        if self.grip>0 or self.pending or self.held or self.release_pending or not self._available():
            return finish("unavailable","near view requires an available empty hand")
        obj = next((o for o in self._scene()["instances"] if o["id"]==candidate_id and _role_match(o,query)),None)
        xyz = base.position(obj) if obj is not None else None
        if xyz is None:
            return finish("unavailable","candidate does not have a current fixed-view surface")
        side_ray = np.asarray(self.obs["eef_pos"])[:2]-xyz[:2]
        if np.linalg.norm(side_ray)<.01:
            return finish("unavailable","insufficient horizontal baseline for a side view")
        if side!="auto":
            side_ray = np.array([-side_ray[1],side_ray[0]]) * (1 if side=="left" else -1)
        key, route = self._inspection_route(obj,side_ray,query,exact_side=side!="auto")
        if not route:
            return finish("unavailable","no reachable collision-checked viewpoint")
        self.looked.add(key)
        for goal in route:
            if not self._move(goal,phase="instance_view"):
                return finish("unconfirmed","viewpoint not reached")
        current = self._scene()["instances"]
        obj = next((o for o in current if o["id"]==candidate_id and base.position(o) is not None and
                    np.linalg.norm(base.position(o)-xyz)<=.012),None)
        if obj is None:
            return finish("unconfirmed","fixed surface lost continuity")
        terms = (query,"black bowl") if query=="ramekin" else (query,)
        wrist = [w for w in self._scene("wrist",terms)["instances"] if _role_match(w,query)]
        matches = [w for w in wrist if base.fits_wrist_mask(obj,w,self.obs,self.cal) is True]
        if len(matches)!=1 or any(base.fits_wrist_mask(other,matches[0],self.obs,self.cal) is True
                                 for other in current if base.center(other) is not None and not _same_surface(other,obj)):
            return finish("unconfirmed","no unique wrist semantic mask with agreeing depth")
        if query=="ramekin" and _role_match(matches[0],"black bowl"):
            return finish("unconfirmed","a second view also labels the proposed reference as a black bowl")
        if not hasattr(self,"_v5_observed"):
            self._v5_observed = {}
        self._v5_observed[candidate_id,query] = base.position(obj).copy()
        return finish("corroborated","current fixed surface corroborated by wrist semantics and depth")

    def _geometric_grasps(self,obj,kind):
        if kind!="rim":
            return super()._geometric_grasps(obj,kind)
        surface=base.points(obj)
        floor=base.table_height(base.rgbd_cloud(self.obs,[obj]),surface)
        points=rim_contacts(surface,np.asarray(self.obs["eef_pos"]),floor)
        # The upstream geometry remains available when its measured upper patch is thin.
        original = base.rim_options(surface,np.asarray(self.obs["eef_pos"]))
        points.extend(row for row in original if all(np.linalg.norm(row[0]-p[0])>.006 for p in points))
        poses=[(self.cal.pose_at(c,[0,0,-1],n,self.obs["eef_quat"],self.obs["gripper_qpos"]),w) for c,n,w in points]
        return poses,points

    def _rank_grasps(self,obj,kind):
        ranked=super()._rank_grasps(obj,kind)
        if kind!="rim" or not ranked:
            return ranked
        surface=base.points(obj)
        floor=base.table_height(base.rgbd_cloud(self.obs,[obj]),surface)
        if floor is None or len(surface)<32:
            return ranked
        pose=base.measured_pose(self.obs)
        horizontal=pose[:2,1].copy()
        norm=np.linalg.norm(horizontal)
        if norm<.8:
            return ranked
        jaw=horizontal/norm
        top=float(np.quantile(surface[:,2],.96))
        ring=surface[(surface[:,2]>=max(floor+.024,top-.012))&(surface[:,2]<=top+.009)]
        if len(ring)<12:
            return ranked
        mid=np.quantile(ring[:,:2],[.08,.92],axis=0).mean(0)
        radial=(ring[:,:2]-mid)@jaw
        radius=float(np.quantile(abs(radial),.90))
        if not .020<=radius<=.09:
            return ranked
        pad_z=max(floor+.017,float(np.median(ring[:,2]))-.022)
        side_plans=[]
        for sign in (1.,-1.):
            xy=mid+sign*radius*jaw
            side=ring[np.linalg.norm(ring[:,:2]-xy,axis=1)<.018]
            if len(side)<3:
                continue
            # Derive width from a local measured piece of the thin wall. The jaw spans the inner and outer faces.
            nearby=surface[(np.linalg.norm(surface[:,:2]-xy,axis=1)<.016)&(surface[:,2]>=pad_z-.004)]
            if len(nearby)<6:
                continue
            distances=nearby[:,:2]@jaw
            width=float(np.diff(np.quantile(distances,[.1,.9]))[0])
            if not .002<=width<=.024:
                continue
            target=self.cal.pose_at(np.r_[xy,pad_z], [0,0,-1],np.r_[jaw,0.],
                                    self.obs["eef_quat"],self.obs["gripper_qpos"])
            side_plans.append((target,width,"observed jaw-aligned rim"))
        # Expose the low-rotation, opposed contacts before the diffusion samples. All go through the same IK,
        # sweep, terminal contact and actual lift checks in _select and pick.
        return side_plans+ranked

    def _select(self,obj,kind,approach_m):
        if kind!="rim":
            return super()._select(obj,kind,approach_m)
        surface=base.points(obj)
        if len(surface)<12:
            return super()._select(obj,kind,approach_m)
        old=getattr(self,"_v5_pregrasp_surface",None)
        if (not self.held and not self.pending and self.grip<0 and (old is None or old["id"]!=obj["id"])
                and "depth" in self.obs):
            self._v5_pregrasp_surface=source_frame(self.obs,obj,base.geometry)
        self._v5_rim_center=np.mean(np.quantile(surface[:,:2],[.02,.98],axis=0),axis=0)
        try:
            return super()._select(obj,kind,approach_m)
        finally:
            self._v5_rim_center=None

    def _contact_event(self,tid,goal):
        if self.names.get(tid)=="black bowl":
            self._v5_contact_goal=(tid,goal.copy(),int(self.obs["step"]),tuple(self.checks))
        return super()._contact_event(tid,goal)

    def _close_for(self,pending):
        mark=getattr(self,"_v5_contact_goal",None)
        if pending.query!="black bowl" or not mark or mark[0]!=pending.track_id:
            return super()._close_for(pending)
        if self.held or self.pending or not self._available():
            return False
        tid,goal,step,checks=mark
        err,angle=base.residual(goal,self.obs)
        if step!=int(self.obs["step"]) or checks!=(True,True) or err>base.POS_TOL or angle>base.ROT_TOL:
            return False
        if err<=.001 and angle<=.025:
            return super()._close_for(pending)
        obj=self._track(tid,expected=pending.source_xyz)
        if obj is None:
            return False
        cloud,target=self._motion_cloud([obj],contact_surface=True)
        if not all(self._ok_path(goal,cloud,contact=target)):
            return super()._close_for(pending)
        # The peer fixture closes at the last commanded contact pose, so the OSC can finish approaching
        # the rim. Closing at the position measured on first entering the 12 mm ball can leave both pads outside.
        self.pending=pending
        self.grip=1
        self.turns+=1
        spin=base.Rotation.from_matrix(goal[:3,:3]).as_rotvec()
        self.api.move_to(*goal[:3,3].tolist(),rx=float(spin[0]),ry=float(spin[1]),rz=float(spin[2]),gripper=1)
        self._event("rim_closure",pending.query,tid,target_xyz=goal[:3,3],prior_error_m=err,
                    after_error_m=base.residual(goal,self.obs)[0],opening_m=base.opening(self.obs))
        return True

    def _rim_witness(self,tid,obj,goal,width,reference=None):
        direct=super()._rim_witness(tid,obj,goal,width,reference)
        if direct is not None or reference is None or obj is None or obj["id"]!=tid:
            return direct
        err,angle=base.residual(goal,self.obs)
        tip=self.cal.pad_center(base.measured_pose(self.obs),self.obs["gripper_qpos"])
        if err>base.POS_TOL or angle>base.ROT_TOL or not .0035<base.opening(self.obs)<min(.079,width+.013):
            return None
        from scipy.spatial import cKDTree
        current=self._rim_surface(obj);previous=reference["points"]
        if len(current)<32 or len(previous)<32 or reference["step"]>=int(self.obs["step"]):
            return None
        if (np.linalg.norm(np.median(current,axis=0)-np.median(previous,axis=0))>.009 or
                np.quantile(cKDTree(previous).query(current)[0],.6)>.008):
            return None
        if any(np.any(np.linalg.norm(base.points(o)-tip,axis=1)<.014) for o in self._scene()["instances"]
               if o["id"]!=tid and o["id"] in self.ids.values() and len(base.points(o))):
            return None
        # The rim-patch count comes from the isolated preclosure frame; label its original timestamp.
        # The full target surface used for displacement is freshly measured after closure.
        self._event("rim_probe_evidence",self.names[tid],tid,prior_patch_step=reference["step"],
                    current_surface_points=len(current),opening_m=base.opening(self.obs),
                    reason="tracked fixed scene supports a short checked lift while the closed wrist view is occluded")
        return dict(reference,points=current,mask=base.geometry.mask(obj),residual=err,angle=angle)

    def _distinct_grasp(self,a,b):
        middle=getattr(self,"_v5_rim_center",None)
        if middle is not None:
            q=self.obs["gripper_qpos"]
            u=self.cal.pad_center(a,q)[:2]-middle
            v=self.cal.pad_center(b,q)[:2]-middle
            norm=np.linalg.norm(u)*np.linalg.norm(v)
            if norm<=1e-8 or u@v > np.cos(np.deg2rad(60))*norm:
                return False
        return super()._distinct_grasp(a,b)

    def grasp_options(self,track_id,kind,approach_m=.055):
        choices=super().grasp_options(track_id,kind,approach_m)
        if kind!="rim" or not choices:
            return choices
        obj=self._track(track_id)
        if obj is None:
            return []
        surface=base.points(obj)
        middle=np.mean(np.quantile(surface[:,:2],[.02,.98],axis=0),axis=0)
        plans,_=self._select(obj,kind,approach_m)
        for option,(_,goal,_,_,_) in zip(choices,plans):
            pads=self.cal.pad_center(goal,self.obs["gripper_qpos"])
            delta=pads[:2]-middle
            nearby=surface[np.linalg.norm(surface[:,:2]-pads[:2],axis=1)<.015]
            option["rim_azimuth_deg"]=round(float(np.rad2deg(np.arctan2(delta[1],delta[0]))),1)
            option["rim_contact_height_from_lip_m"]=float(pads[2]-np.quantile(nearby[:,2],.90)) if len(nearby)>=3 else None
        self._event("rim_choices",self.names.get(track_id,""),track_id,options=choices)
        return choices

    def _empty_rim_after_lift(self,track_id,pose):
        history=getattr(self,"_v5_rim_grip",{})
        lift=history.get("lift",{})
        closed=history.get("grip_observation",{}).get("opening_m")
        if (history.get("track_id")!=track_id or lift.get("same_id") is not True
                or lift.get("wrist_between") is not False or closed is None
                or not .001<=base.opening(self.obs)<=.0035 or closed-base.opening(self.obs)<.008):
            return False
        names=("eef_after_xyz","eef_before_xyz","object_after_xyz","object_before_xyz")
        if any(lift.get(k) is None for k in names):
            return False
        hand_after,hand_before,obj_after,obj_before=(np.asarray(lift[k]) for k in names)
        return bool(hand_after[2]-hand_before[2]>=.012 and abs(obj_after[2]-obj_before[2])<=.004
                    and np.linalg.norm(obj_after-obj_before)<=.012 and np.linalg.norm(pose[:3,3]-hand_after)<=.004)

    def _clear_to_open_in_place(self,obj,pose,floor):
        if not isinstance(self.ik,base.PandaIK):
            return False
        cloud=self._motion_cloud(())
        depth=np.asarray(self.obs["depth"]["agentview"]).squeeze()
        robot=base.public_panda_surface(depth.shape).render(self.obs)
        cloud=cloud[~base.self_matches(self.obs,cloud,robot)]
        # Exclude only measured robot points. Even the bowl and unlabelled table stay in the sweep.
        if not len(cloud):
            return False
        original=base.hand_volume(cloud,pose,self.cal,base.opening(self.obs),inflation=.003)
        for opening in np.linspace(base.opening(self.obs),self.cal.maximum_opening_m,16):
            if np.any(base.hand_volume(cloud,pose,self.cal,opening,inflation=.003) & ~original):
                return False
        tip=self.cal.pad_center(pose,self.obs["gripper_qpos"])
        return bool(tip[2]-.012>floor)

    def recover_grasp(self,track_id):
        if self.names.get(track_id)!="black bowl" or self.held or self.release_pending:
            return False
        pending=self.pending
        if pending is None:
            return self.grip<0
        if pending.track_id!=track_id or not self._available():
            return False
        if self._recover_pending():
            return True
        # Reinspect at the supported source. No unverified object may be carried laterally.
        obj=self._track(track_id)
        if obj is None or pending.support_z is None or self.grip<=0:
            return False
        floor=base.table_height(base.rgbd_cloud(self.obs,[obj]),base.points(obj))
        xyz=base.position(obj)
        pose=base.measured_pose(self.obs)
        delta=pose[:3,3]-pending.contact_pose[:3,3]
        _,angle=base.residual(pending.contact_pose,self.obs)
        # Re-associate a resting bowl with its current measured location after a slip. The wrist and
        # hand/object displacement refer to the actual trial lift, independently of the old source center.
        bottom=float(np.quantile(base.points(obj)[:,2],.03))
        supported=(floor is not None and abs(floor-pending.support_z)<=.006 and -.006<=bottom-floor<=.010)
        volume,_=base.wrist_pad_observation(self.obs,pose,self.cal)
        if (supported and volume is not None and not volume.any() and self._empty_rim_after_lift(track_id,pose)
                and self._clear_to_open_in_place(obj,pose,floor)):
            self._event("rim_recovery",pending.query,track_id,status="verified_empty",current_center=xyz,
                        reason="empty pads, supported re-observed bowl and measured clear opening sweep")
            if self._jaw(False) and base.opening(self.obs)>=.066:
                self.pending=None
                self.expected[track_id]=xyz.copy()
                return True
            return False
        if (floor is None or abs(floor-pending.support_z)>.006 or
                not -.006<=np.quantile(base.points(obj)[:,2],.03)-floor<=.010 or
                np.linalg.norm(xyz-pending.source_xyz)>.012 or abs(xyz[2]-pending.source_xyz[2])>.003 or
                np.linalg.norm(delta[:2])>.006 or not .004<delta[2]<=.032 or angle>base.ROT_TOL):
            self._event("rim_recovery",track_id=track_id,status="rejected",reason="original source support or vertical return unverified")
            return False
        if volume is None or volume.any():
            return False
        if self._empty_rim_after_lift(track_id,pose) and self._clear_to_open_in_place(obj,pose,floor):
            self._event("rim_recovery",pending.query,track_id,status="verified_empty",
                        reason="supported bowl did not follow the hand, corroborated empty pads and clear opening sweep")
            if self._jaw(False) and base.opening(self.obs)>=.066:
                self.pending=None
                return True
            return False
        # Include a possible payload envelope and the entire scene; no target exclusions on this return.
        radius=base.footprint(obj)
        payload=(xyz[:2]-pose[:2,3],radius,max(.003,pose[2,3]-floor),
                 max(.003,np.quantile(base.points(obj)[:,2],.97)-pose[2,3]))
        if not self._move(pending.contact_pose,payload=payload,phase="supported_grasp_return",focus=track_id):
            return False
        return self._recover_pending()
