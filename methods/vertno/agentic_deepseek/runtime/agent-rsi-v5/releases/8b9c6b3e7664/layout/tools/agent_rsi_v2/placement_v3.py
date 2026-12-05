"""Active RGB-D container measurements and individually checked carrying routes."""
import numpy as np

if __package__:
    from .contracts import PandaIK, measured_pose
    from .panda_self_depth import public_panda_surface, self_matches
    from .providers import grasp_geometry as geom
else:
    from contracts import PandaIK, measured_pose
    from panda_self_depth import public_panda_surface, self_matches
    from providers import grasp_geometry as geom


def matches_rim(first, second, tolerance=.014):
    angles = np.arange(16)*np.pi/8
    normals = np.stack((np.cos(angles),np.sin(angles)))
    return (abs(first[2]-second[2]) <= .010 and
            np.max(abs((first[0]@normals).max(0)-(second[0]@normals).max(0))) <= tolerance)


def agrees_with_visible_edge(fixed, rim):
    surface = geom.points(fixed)
    if len(surface)<24:
        return False
    upper = surface[abs(surface[:,2]-rim[2]) <= .010,:2]
    if len(upper)<12:
        return False
    margin = -(upper @ rim[1][:,:2].T + rim[1][:,2]).max(axis=1)
    edge = upper[abs(margin)<.013]
    if len(edge)<12 or np.mean(margin < -.018)>.15:
        return False
    middle = (rim[0].min(0)+rim[0].max(0))/2
    sectors=(edge[:,0]>middle[0]).astype(int)*2+(edge[:,1]>middle[1])
    return np.count_nonzero(np.bincount(sectors,minlength=4)>=3)>=2


def select_wrist_rim(fixed, wrist_surface, fixed_rim):
    """Both views must support the physical location and height of the registered mouth."""
    wrist_rim=geom.basket_rim({"points":wrist_surface})
    if wrist_rim is not None and agrees_with_visible_edge(fixed,wrist_rim):
        if fixed_rim is None or matches_rim(fixed_rim,wrist_rim):
            return wrist_rim
    if fixed_rim is not None and agrees_with_visible_edge({"points":wrist_surface},fixed_rim):
        return fixed_rim
    return None


def depth_supported_basin(fixed,xyz,eye,rim):
    """When a close wrist image lacks a basket mask, match its measured mouth and lower side walls."""
    if rim is None or len(xyz)<64:return None
    from scipy.spatial import cKDTree
    hull,planes,top=rim;known=geom.points(fixed)
    margin=lambda a:-(a[:,:2]@planes[:,:2].T+planes[:,2]).max(axis=1)
    center=(hull.max(0)+hull.min(0))/2
    quadrants=lambda a:(a[:,0]>center[0]).astype(int)*2+(a[:,1]>center[1])
    rim_material=known[(abs(known[:,2]-top)<.011)&(abs(margin(known))<.012)]
    if len(rim_material)<18:return None
    edge=xyz[(abs(xyz[:,2]-top)<.011)&(abs(margin(xyz))<.012)]
    if len(edge)<18:return None
    matched=edge[cKDTree(rim_material).query(edge)[0]<.006]
    if len(matched)<18 or sum(np.bincount(quadrants(matched),minlength=4)>=4)<3:return None
    wall=known[(abs(margin(known))<.015)&(known[:,2]<top-.025)];q=quadrants(wall)
    feet=[np.quantile(wall[q==i,2],.08) for i in range(4) if (q==i).sum()>=8]
    if len(feet)<2:return None
    base=float(np.sort(feet)[1]);seen=xyz[geom.through_opening(xyz,eye,rim)]
    floor=seen[(abs(seen[:,2]-base)<.012)&(margin(seen)>.012)]
    if len(floor)<64 or sum(np.bincount(quadrants(floor),minlength=4)>=8)<3:return None
    levels=np.round(floor[:,2]/.003).astype(int)
    values,counts=np.unique(levels,return_counts=True);height=values[np.argmax(counts)]*.003
    band=floor[abs(floor[:,2]-height)<=.004]
    if len(band)<48 or np.ptp(band[:,:2],axis=0).min()<.04:return None
    return band


class PlacementSkills:
    def _placement_event(self, tid, stage, reason, *, reached=(), unread=(), **more):
        self._event("placement_trace", self.names.get(tid,""), tid, phase=stage, reason=reason,
                    reached=list(reached), unread=list(unread), **more)

    def _basket_memory(self, tid, obj):
        saved = getattr(self,"container_maps",{}).get(tid)
        if not saved or self.ids.get(tid)!=obj.get("id"):
            return None
        current = geom.basket_rim(obj)
        if (current is not None and matches_rim(current,saved["rim"])) or agrees_with_visible_edge(obj,saved["rim"]):
            return saved
        return None

    def _survey_sample(self, tid, fixed, payload=None):
        obs=self.obs
        pose=measured_pose(obs)
        axes=np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        camera=np.eye(4)
        camera[:3,:3]=pose[:3,:3]@axes
        camera[:3,3]=pose[:3,3]+pose[:3,:3]@np.array([.05,0.,-.097])
        intr=obs["camera_intrinsics"].get("robot0_eye_in_hand",obs["camera_intrinsics"].get("wrist"))
        if intr is None:return None
        cam=dict(obs,depth={"agentview":obs["depth"]["wrist"]},camera_intrinsics={"agentview":intr},
                 camera_extrinsics={"agentview":camera})
        depth=np.asarray(obs["depth"]["wrist"]).squeeze()
        robot=public_panda_surface(depth.shape).render(cam) if isinstance(self.ik,PandaIK) else None
        def cleaned(points):
            if robot is not None:
                points=points[~self_matches(cam,points,robot)]
            if payload is not None and self.held is not None:
                center=geom.center(payload)
                if center is not None:
                    low=pose[2,3]-self.held.below[1]-.005; high=pose[2,3]+self.held.above+.005
                    own=(np.linalg.norm(points[:,:2]-center[:2],axis=1)<=self.held.radius+.005)&(points[:,2]>=low)&(points[:,2]<=high)
                    points=points[~own]
            return points
        candidates=[]
        fixed_rim=geom.basket_rim(fixed)
        wrist_objects=self._scene("wrist",("basket",))["instances"]
        saw_basket=any(geom.matches(obj,"basket") for obj in wrist_objects)
        for obj in wrist_objects:
            mask=geom.mask(obj)
            if not geom.matches(obj,"basket") or mask is None or mask.shape!=depth.shape:continue
            material=cleaned(geom.rgbd_cloud(cam,[{"mask":~mask}],stride=1))
            rim=select_wrist_rim(fixed,material,fixed_rim)
            if rim is not None:candidates.append((rim,material))
        world=cleaned(geom.rgbd_cloud(cam,stride=1))
        if not saw_basket and fixed_rim is not None:
            floor=depth_supported_basin(fixed,world,camera[:3,3],fixed_rim)
            if floor is not None:
                self._placement_event(tid,"survey_registration","calibrated depth agrees with fixed rim and lower walls",
                                      reached=("rim_registration","floor_fit"),floor_points=len(floor),source_camera="wrist")
                return fixed_rim,(camera[:3,3],world,floor)
        if len(candidates)!=1:return None
        rim,material=candidates[0]
        return rim,(camera[:3,3],world,material)

    def observe_container(self, container_id, side="center"):
        """Move the wrist to inspect a registered container and retain corroborated public RGB-D."""
        if side not in ("center","near","far","left","right") or self.pending or self.release_pending:return False
        if self.names.get(container_id)!="basket":return False
        fixed=self._track(container_id)
        if fixed is None:return self._gap("basket","fixed camera lost the container before observation","S1",container_id)
        pts=geom.points(fixed)
        if len(pts)<24:return self._gap("basket","insufficient basketwork depth for a survey target","S1",container_id)
        rim=geom.basket_rim(fixed)
        bounds=pts[:,:2] if rim is None else rim[0]
        ctr=(np.quantile(bounds,.98,axis=0)+np.quantile(bounds,.02,axis=0))/2
        rim_z=float(np.quantile(pts[:,2],.94)) if rim is None else rim[2]
        span=np.maximum(.03,np.quantile(bounds,.95,axis=0)-np.quantile(bounds,.05,axis=0))
        start=measured_pose(self.obs)
        attitude=start[:3,:3]
        if start[2,2]>-.62:
            attitude=getattr(self,"_survey_attitude",None)
            if attitude is None or self.held:
                return self._gap("basket","no previously observed empty-hand downward attitude for surveying","S1",container_id)
        offset={"center":(0,0),"near":(0,-.22),"far":(0,.22),"left":(-.22,0),"right":(.22,0)}[side]
        focus=ctr+np.array(offset)*span
        goal=start.copy()
        goal[:3,:3]=attitude
        # Select a working distance from observed mouth size; never move below the rim.
        clearance=float(np.clip(np.max(span)*1.1,.14,.25))
        goal[2,3]=rim_z+clearance
        eye=goal[:3,:3]@np.array([.05,0.,-.097]);axis=goal[:3,2]
        d=(rim_z-goal[2,3]-eye[2])/axis[2]
        goal[:2,3]=focus-eye[:2]-d*axis[:2]
        obj=self._carried() if self.held else None
        if self.held and obj is None:return self._gap("basket","payload could not be re-observed before survey","S4",container_id)
        payload=(self.held.offset[:2],self.held.radius,self.held.below[1],self.held.above) if self.held else None
        if not self._checked_route(goal,obj,payload,(container_id,),phase="basket_view",focus=self.held.track_id if self.held else None):
            return self._gap("basket","no checked path to the requested survey view","S4" if self.held else "S1",container_id)
        fixed=self._track(container_id)
        if fixed is None:return self._gap("basket","container lost after survey motion","S1",container_id)
        obj=self._carried() if self.held else None
        if self.held and obj is None:return False
        sample=self._survey_sample(container_id,fixed,obj)
        if sample is None:return self._gap("basket","wrist basket outline did not register to the fixed camera","S1",container_id)
        rim,view=sample
        previous=self._basket_memory(container_id,fixed)
        views=list(previous["views"]) if previous and matches_rim(rim,previous["rim"]) else []
        views.append(view)
        if not hasattr(self,"container_maps"):self.container_maps={}
        self.container_maps[container_id]={"rim":rim,"views":views[-4:],"step":int(self.obs["step"])}
        box=self._container(container_id,fixed,self.held.track_id if self.held else None)
        self._placement_event(container_id,"survey","registered wrist observation",reached=("rim_registration","floor_fit"),
            source_camera="wrist",side=side,accepted_views=len(views[-4:]),floor_points=len(box.floor_xy) if box else 0,
            floor_height_m=box.support_z if box else None)
        return box is not None and box.support_z is not None

    def container_report(self, container_id, track_id=None):
        obj=self._track(container_id) if container_id in self.names else None
        held=self.held if self.held and self.held.track_id==track_id else None
        box=self._container(container_id,obj,held.track_id if held else None) if obj is not None else None
        if box is None:return {"status":"missing_rim_or_surface","seen_floor":False,"counts":{}}
        target=self._track(track_id) if track_id in self.names and not held else None
        radius=held.radius if held else None
        if target is not None:
            from_radius=np.linalg.norm(geom.points(target)[:,:2]-geom.center(target)[:2],axis=1)
            if len(from_radius)>=12:radius=float(np.quantile(from_radius,.96))
        result={"status":"measured" if box.support_z is not None else "floor_unknown","seen_floor":box.support_z is not None,
                "radius_m":radius,"floor_points":len(box.floor_xy),"rim_z_m":float(box.rim_z),"support_z_m":box.support_z,
                "known_views":len((getattr(self,"container_maps",{}).get(container_id) or {}).get("views",[])),
                "counts":{}}
        if radius is not None:
            _,results=box.candidate_sites(radius)
            result["counts"]=results
            site=box.spot(radius)
            if site is not None:result["support_z_m"]=box.support_interval(site)[1]
        return result

    def _checked_route(self, goal, obj, payload, protected_ids, *, phase, focus):
        """Check the whole route, then re-observe and recheck each executed segment."""
        start=measured_pose(self.obs)
        guards=[self._track(t) for t in protected_ids]
        if any(g is None for g in guards):return False
        guard=np.vstack([geom.points(g) for g in guards]) if guards else None
        ignored=[obj] if obj is not None else []
        cloud=self._motion_cloud(ignored)
        # If the direct segment is clear, avoid spending a transit macro.
        routes=[[goal]]
        vec=goal[:2,3]-start[:2,3]
        length=np.linalg.norm(vec)
        if length>.015:
            forward=vec/length; sideways=np.array([-forward[1],forward[0]])
            off=np.zeros(2) if payload is None else payload[0]
            radius=.046 if payload is None else max(.046,payload[1])
            below=.035 if payload is None else max(.035,payload[2])
            delta=cloud[:,:2]-start[:2,3]-off
            u=delta@forward;v=delta@sideways
            corridor=(u>=0)&(u<=length)&(abs(v)<=radius+.035)
            local=cloud[corridor]
            heights=[max(start[2,3],goal[2,3])+.035]
            if len(local):
                heights.append(max(heights[0],float(np.max(local[:,2]))+below+.020))
            for z in sorted(set(heights)):
                if z>max(start[2,3],goal[2,3])+.25:continue
                up=start.copy(); up[2,3]=z; over=goal.copy(); over[2,3]=z
                routes.append([up,over,goal])
                for side in (-1,1):
                    mid=over.copy();mid[:2,3]=(start[:2,3]+goal[:2,3])/2+side*sideways*(radius+.045)
                    routes.append([up,mid,over,goal])
        for route in routes:
            clean=[];prev=start
            for waypoint in route:
                if np.linalg.norm(waypoint[:3,3]-prev[:3,3])>.006 or np.linalg.norm(waypoint[:3,:3]-prev[:3,:3])>.05:
                    clean.append(waypoint);prev=waypoint
            if len(clean)>self.max_turns-self.turns:continue
            if not all(all(self._ok_path(end,cloud,payload,start=beg,protected=guard)) for beg,end in zip([start,*clean],clean)):continue
            for end in clean:
                live=self._carried() if payload is not None else None
                if payload is not None and live is None:
                    self._placement_event(focus,"route","payload no longer independently tracked");return False
                if not self._move(end,[live] if live is not None else [],payload,protected_ids,phase=phase,focus=focus):return False
            return True
        self._placement_event(focus,phase,"no collision-free complete route",reached=("route_search",),
                              tried_routes=len(routes),remaining_macros=self.max_turns-self.turns)
        return False

    def carry_segment(self, track_id, container_id, segment="over", clearance_m=.05):
        held=self.held
        if held is None or held.track_id!=track_id or self.release_pending or not .025<=clearance_m<=.08:return False
        if segment not in ("lift","over"):return False
        obj=self._carried();container=self._track(container_id)
        if obj is None or container is None:return self._gap(held.query,"payload or container lost before carry","S4",track_id)
        box=self._container(container_id,container,track_id)
        if box is None:return self._gap(held.query,"container geometry unavailable for carry","S4",track_id)
        target=measured_pose(self.obs).copy()
        target[2,3]=max(target[2,3],box.rim_z+held.below[1]+clearance_m)
        if segment=="over":
            center=box.spot(held.radius)
            if center is None:return self._gap(held.query,"no measured site for the current payload","S4",track_id)
            target[:2,3]=center-held.offset[:2]
        payload=(held.offset[:2],held.radius,held.below[1],held.above)
        return self._checked_route(target,obj,payload,(container_id,),phase="carry_"+segment,focus=track_id)
