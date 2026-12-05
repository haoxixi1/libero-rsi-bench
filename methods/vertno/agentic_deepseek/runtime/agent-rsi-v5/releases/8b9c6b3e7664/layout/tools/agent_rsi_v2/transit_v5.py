"""Plan an alternative open-hand transit around clutter while preserving final target-contact checks."""
import numpy as np
from skills_v2 import PACKAGES, PandaIK, measured_pose, opening, points, position, public_panda_surface, self_matches


def clearance_height(start, target, world, approach):
    """Bound the top of observed obstacles in the open hand's horizontal corridor."""
    xy=position(target)[:2]
    line=xy-start[:2,3];length=np.linalg.norm(line)
    if length<.035:return None
    direction=line/length
    along=(world[:,:2]-start[:2,3])@direction
    nearest=start[:2,3]+np.clip(along,0.,length)[:,None]*direction
    corridor=world[(np.linalg.norm(world[:,:2]-nearest,axis=1)<.075)&(along>=-.025)&(along<=length+.025)]
    if not len(corridor):return None
    top=float(np.quantile(points(target)[:,2],.98))
    # When leaving a side-on camera view the open palm may hang below the tool site.
    # Its downward extent is bounded by projecting the stock gripper's local envelope.
    corners=np.array([[x,y,z] for x in (-.033,.033) for y in (-.056,.056) for z in (-.106,.013)])
    below=max(.016,float(-(corners@start[:3,:3].T)[:,2].min()))
    return max(float(start[2,3])+.025,top+approach+.025,float(corridor[:,2].max())+below+.018)


def hover_poses(preferred,current,xy,height):
    """An open-hand waypoint has no grasp yaw constraint; test observed and symmetric wrist orientations."""
    poses=[]
    down=np.array([0.,0.,-1.])
    axis=current[:3,1].copy();axis[2]=0.
    if np.linalg.norm(axis)<.1:
        axis=current[:3,0].copy();axis[2]=0.
    axis/=np.linalg.norm(axis)
    cross=np.cross(down,axis)
    rotations=[preferred[:3,:3],current[:3,:3]]
    for jaw in (axis,-axis,cross,-cross):
        rotations.append(np.column_stack((np.cross(jaw,down),jaw,down)))
    for rotation in rotations:
        if any(np.linalg.norm(old[:3,:3]-rotation)<.04 for old in poses):continue
        pose=np.eye(4);pose[:3,:3]=rotation;pose[:2,3]=xy;pose[2,3]=height
        poses.append(pose)
    return poses


class TransitSkillsMixin:
    def look_closer(self,query,exclude=(),side="auto"):
        when=self.turns
        answer=super().look_closer(query,exclude,side)
        if self.turns>when and self.held is None and self.pending is None and self.grip<0:
            self._v5_inspected_at=int(self.obs["step"])
        return answer

    def _exit_inspection(self,track_id,obj,approach,grasp_rank):
        start=measured_pose(self.obs);world=self._motion_cloud(())
        if isinstance(self.ik,PandaIK):
            image=np.asarray(self.obs["depth"]["agentview"]).squeeze()
            robot=public_panda_surface(image.shape).render(self.obs)
            world=world[~self_matches(self.obs,world,robot)]
        level=clearance_height(start,obj,world,approach)
        if level is None:return True
        lift=start.copy();lift[2,3]=level
        self._event("inspection_transit",self.names[track_id],track_id,phase="lift",height_m=level,
                    source_xyz=start[:3,3],target_xyz=position(obj))
        if not self._move(lift,protected_ids=(track_id,),phase="inspection_retreat",focus=track_id):
            return False
        current=self._track(track_id,expected=position(obj))
        if current is None:
            self._gap(self.names[track_id],"package no longer registered after straight inspection retreat","S2",track_id)
            return False
        # Face down only in clear space. The measured cylinder and selected grasp give the new XY.
        options,_=self._select(current,"can",approach)
        if len(options)>grasp_rank:over=options[grasp_rank][0].copy()
        else:
            over=measured_pose(self.obs)
            jaw=over[:3,1].copy();jaw[2]=0.
            if np.linalg.norm(jaw)<.01:
                jaw=over[:3,0].copy();jaw[2]=0.
            over=self.cal.pose_at(position(current),np.array([0.,0.,-1.]),jaw,self.obs["eef_quat"],self.obs["gripper_qpos"])
        xy=over[:2,3].copy()
        for phase in ("over","midpoint","over_after_midpoint"):
            current=self._track(track_id,expected=position(obj))
            if current is None:return False
            start=measured_pose(self.obs)
            if phase=="midpoint" and (np.linalg.norm(start[:2,3]-xy)<.09 or self.max_turns-self.turns<6):return False
            waypoint=(start[:2,3]+xy)*.5 if phase=="midpoint" else xy
            full=self._motion_cloud(())
            poses=hover_poses(over,start,waypoint,level)
            valid=next((p for p in poses if all(self._ok_path(p,full,pre_target=points(current)))),None)
            if valid is None:
                if phase=="over":continue
                self._gap(self.names[track_id],"no checked horizontal clearance waypoint","S2",track_id)
                return False
            self._event("inspection_transit",self.names[track_id],track_id,phase=phase,height_m=level,goal_xyz=valid[:3,3])
            if not self._move(valid,protected_ids=(track_id,),phase="inspection_cross",focus=track_id):return False
            if phase!="midpoint":return True
        return False

    def pick(self,track_id,kind,approach_m=.055,lift_m=.032,grasp_rank=0):
        recent=getattr(self,"_v5_inspected_at",None)
        if (kind=="can" and recent is not None and recent==self.obs["step"] and self.held is None
                and self.pending is None and self.grip<0 and not self.release_pending and self.names.get(track_id) in PACKAGES
                and isinstance(approach_m,(int,float)) and .035<=approach_m<=.085
                and isinstance(lift_m,(int,float)) and .025<=lift_m<=.055
                and type(grasp_rank) is int and 0<=grasp_rank<=2 and self._available()
                and isinstance(self.ik,PandaIK) and opening(self.obs)>.025):
            obj=self._track(track_id)
            if obj is not None and self.max_turns-self.turns>=6:
                if not self._exit_inspection(track_id,obj,approach_m,grasp_rank):return False
                self._v5_inspected_at=None
        return super().pick(track_id,kind,approach_m,lift_m,grasp_rank)

    def _approach_selection(self, track_id, obj, kind, plan):
        # The inherited final insertion checks only the target at the inner pads, with every neighbor protected.
        # A transit refusal may have a clear, vertically staged route around the obstacle.
        # Never retry a contact as an empty free-space move or alter an approach with a closed grip.
        start_turns = self.turns
        before, retry_contact = super()._approach_selection(track_id, obj, kind, plan)
        if before is not None or retry_contact or kind != "can" or self.grip > 0 or self.held or self.pending:
            return before, retry_contact
        if self.turns != start_turns or not self._available():
            return before, retry_contact
        pre, goal, width, source, via = plan
        if via is not None:
            return before, retry_contact
        current = self._track(track_id, expected=position(obj))
        if current is None:
            return before, retry_contact
        full = self._motion_cloud(())
        waypoint = self._pregrasp_waypoint(pre, current, full)
        if waypoint is None:
            return before, retry_contact
        self._event("grasp_plan", self.names[track_id], track_id, phase="alternative_transit", status="selected",
                    reason="direct pregrasp route blocked; open-hand transit via a fully checked waypoint",
                    pre_xyz=pre[:3,3], waypoint_xyz=waypoint[:3,3], source=source)
        return super()._approach_selection(track_id, current, kind, (pre, goal, width, source, waypoint))
