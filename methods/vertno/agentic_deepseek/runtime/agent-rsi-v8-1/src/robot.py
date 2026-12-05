"""V8 shared real-simulator actions. Every issued command enters the course macro counter."""
import numpy as np
from scipy.spatial.transform import Rotation
import skills_v2 as base
from scene import Perception, describe, down_rotation, xyz


class Robot(Perception):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._seen, self._anchors, self._landed, self._tries = {}, {}, {}, {}
        self._cargo = self._table = None
        self._origin = xyz(self.obs["eef_pos"])
        axes = Rotation.from_quat(self.obs["eef_quat"]).as_matrix()
        self._heading = float(np.arctan2(axes[1,0], axes[0,0]))

    def robot_state(self):
        obs=self.obs
        return {"eef_xyz":xyz(obs["eef_pos"]).tolist(),"eef_quat":np.asarray(obs["eef_quat"]).tolist(),
                "eef_aa":Rotation.from_quat(obs["eef_quat"]).as_rotvec().tolist(),
                "opening_m":base.opening(obs),"step":int(obs["step"]),"macros_used":self.turns,
                "macros_remaining":self.max_turns-self.turns}

    def _floor(self):
        if self._table is None:
            cloud=base.rgbd_cloud(self.obs, stride=4)
            local=cloud[(np.linalg.norm(cloud[:,:2]-self._origin[:2],axis=1)<.80)&
                        (cloud[:,2]<self._origin[2]-.02)&(cloud[:,2]>self._origin[2]-.90)]
            if len(local)>=28:
                levels,counts=np.unique(np.round(local[:,2]/.005),return_counts=True)
                for index in np.argsort(-counts):
                    patch=local[abs(local[:,2]-levels[index]*.005)<.003]
                    if len(patch)>=28 and min(np.ptp(patch[:,:2],axis=0))>.15:
                        self._table=float(np.median(patch[:,2]))
                        break
        return self._table

    def _action(self, target, rotation, grip, phase):
        goal, aa = xyz(target), xyz(rotation)
        before=self.robot_state()
        table=self._floor()
        cause=None
        if not self._available():
            cause="macro or physical step limit"
        elif np.linalg.norm(goal-self._origin)>1.05 or table is None or not table+.006<=goal[2]<=table+.85:
            cause="outside observed tabletop workspace"
        if cause:
            self._event("v8_action", phase=phase, status="not_issued",reason=cause,goal_xyz=goal)
            return {**before,"ok":False,"issued":False,"reason":cause,"opening_before_m":before["opening_m"]}
        self.grip=1 if grip>0 else -1
        self.turns+=1
        self._event("v8_command",phase=phase,goal_xyz=goal,rot_aa=aa,gripper=self.grip,macro_number=self.turns)
        self.api.move_to(*goal.tolist(),rx=float(aa[0]),ry=float(aa[1]),rz=float(aa[2]),gripper=self.grip)
        after=self.robot_state()
        gap=float(np.linalg.norm(goal-xyz(after["eef_xyz"])))
        angle=float((Rotation.from_rotvec(aa).inv()*Rotation.from_quat(after["eef_quat"])).magnitude())
        ok=gap<=base.POS_TOL and angle<=base.ROT_TOL
        self._event("motion_check",phase=phase,status="arrived" if ok else "residual",
                    goal_xyz=goal,eef_xyz=after["eef_xyz"],rot_aa=aa,residual_m=gap,angle_rad=angle,
                    opening_m=after["opening_m"],reason="course servo endpoint measured")
        if phase in ("close_on_target","test_lift","carry_across","release","drawer_pull"):
            self._record_surfaces(phase)
        return {**after,"ok":ok,"issued":True,"phase":phase,"goal_xyz":goal.tolist(),"residual_m":gap,"angle_rad":angle,
                "opening_before_m":before["opening_m"],"opening_after_m":after["opening_m"]}

    def _record_surfaces(self,phase):
        # Independent observation for interpretation. It neither decides movement nor awards a stage.
        scene=next((v for (step,view,queries),v in self.cache.items()
                    if step==int(self.obs["step"]) and view=="agentview"),None)
        visible=[]
        for obj in scene["instances"] if scene else ():
            center=base.position(obj)
            if center is not None:
                visible.append({"id":obj["id"],"label":obj.get("label"),"xyz":center.tolist()})
        self._event("v8_visible_surfaces",phase=phase,eef_xyz=self.obs["eef_pos"],
                    opening_m=base.opening(self.obs),visible=visible if scene else None)

    def move_to(self, xyz, rot_aa=None, yaw=None, orientation="top_down"):
        if rot_aa is None:
            if orientation=="keep":
                rot_aa=self.robot_state()["eef_aa"]
            elif orientation=="top_down":
                rot_aa=down_rotation(self._heading if yaw is None else yaw)
            elif orientation=="front" and yaw is not None:
                inward=np.array([np.cos(yaw),np.sin(yaw),0.])
                pose=self.cal.pose_at(np.asarray(xyz),inward,[0.,0.,1.],self.obs["eef_quat"],self.obs["gripper_qpos"])
                rot_aa=Rotation.from_matrix(pose[:3,:3]).as_rotvec()
            else:
                return {"ok":False,"issued":False,"reason":"specify a world-facing yaw for front orientation"}
        return self._action(xyz,rot_aa,self.grip,"move_to")

    def _reach(self,target,rotation,grip,phase):
        # The course controller returns after 40 steps even if a long move is still converging.
        # A composed action may spend one more macro at the same goal. Never accept an out-of-tolerance pose.
        before=self.robot_state()
        result=self._action(target,rotation,grip,phase)
        if result["ok"] or not result["issued"] or not self._available():
            return result
        initial=float(np.linalg.norm(xyz(target)-xyz(before["eef_xyz"])))
        initial_angle=float((Rotation.from_rotvec(xyz(rotation)).inv()*Rotation.from_quat(before["eef_quat"])).magnitude())
        if initial-result["residual_m"]>=base.POS_TOL or initial_angle-result["angle_rad"]>=base.ROT_TOL:
            return self._action(target,rotation,grip,phase+"_continue")
        return result

    def move_delta(self, dxyz, drpy=None):
        rot=Rotation.from_quat(self.obs["eef_quat"])
        if drpy is not None:
            rot=Rotation.from_euler("xyz",xyz(drpy))*rot
        return self._action(xyz(self.obs["eef_pos"])+xyz(dxyz),rot.as_rotvec(),self.grip,"move_delta")

    def _jaw_here(self, close):
        state=self.robot_state()
        result=self._action(state["eef_xyz"],state["eef_aa"],1 if close else -1,"close_gripper" if close else "open_gripper")
        if result["issued"] and not close:
            self._cargo=None
        return result

    def open_gripper(self):
        return self._jaw_here(False)

    def close_gripper(self):
        return self._jaw_here(True)

    def pick_at(self, grasp_xyz, approach_dz=.085, lift_dz=.115, rot_aa=None, yaw=None, min_opening_m=.003):
        at=xyz(grasp_xyz)
        rot=xyz(rot_aa) if rot_aa is not None else down_rotation(self._heading if yaw is None else yaw)
        if not .025<=approach_dz<=.22 or not .02<=lift_dz<=.25 or not .001<=min_opening_m<=.075:
            return {"ok":False,"reason":"metric grasp arguments outside tool range"}
        if self.grip>0 and not self.open_gripper()["issued"]:
            return {"ok":False,"reason":"open not available"}
        for phase, target in (("pregrasp",at+[0,0,approach_dz]),("contact",at)):
            result=self._reach(target,rot,-1,phase)
            if not result["ok"]:
                return {**result,"reason":phase+" not reached"}
        closed=self._action(at,rot,1,"close_on_target")
        if not closed["issued"]:
            return closed
        lift=self._reach(at+[0,0,lift_dz],rot,1,"test_lift")
        loaded=bool(lift["ok"] and lift["opening_m"]>=min_opening_m)
        return {**lift,"ok":loaded,"reached_lift":lift["ok"],"observed_closed_m":closed["opening_m"],
                "observed_lifted_m":lift["opening_m"],"reason":"loaded gap" if loaded else "empty gap or lift not reached"}

    def pick(self, track_id, kind, approach_m=.085, lift_m=.115, grasp_rank=None, choice=None):
        if self._cargo:
            return False
        obj=self._instance(track_id,True)
        rows=self._geometry_grasps(obj,kind) if obj is not None else []
        if not rows:
            return self._gap(self.names.get(track_id,""),"no measurable grasp geometry","S2",track_id)
        rank=self._tries.get(track_id,0) if grasp_rank is None else grasp_rank
        if type(rank) is not int or not 0<=rank<len(rows):
            return False
        row=rows[rank]
        pre=base.position(obj)
        self._tries[track_id]=rank+1
        result=self.pick_at(row["grasp_xyz"],approach_m,lift_m,row["rot_aa"],min_opening_m=row["min_opening_m"])
        current=self._instance(track_id,True) if result.get("issued") else None
        after=base.position(current) if current is not None else None
        self._event("v8_grip",self.names.get(track_id,""),track_id,
                    before_xyz=pre,after_xyz=after,source=row["source"],result=result)
        if not result["ok"]:
            return False
        self._cargo={"id":track_id,"offset":xyz(row["grasp_xyz"])[:2]-np.asarray(row["object_center_xy"]),
                     "rotation":row["rot_aa"],"floor_to_hand":row["grasp_xyz"][2]-row["table_z"],
                     "kind":kind,"minimum":row["min_opening_m"]}
        return True

    def holding(self, track_id=None):
        return bool(self._cargo and (track_id is None or self._cargo["id"]==track_id) and self.grip>0
                    and base.opening(self.obs)>=self._cargo["minimum"])

    def hand_state(self):
        state="held" if self.holding() else "empty" if self.grip<0 else "uncertain"
        return {**self.robot_state(),"state":state,"track_id":self._cargo["id"] if self._cargo else None}

    def recover_grasp(self, track_id):
        if self._cargo:
            return False
        return self.grip<0 or bool(self.open_gripper()["ok"])

    def place_at(self, target_xyz, transit_z=None, drop_dz=.04, retreat_dz=.095, rot_aa=None, yaw=None):
        target=xyz(target_xyz).copy()
        target[2]+=float(drop_dz)
        now=xyz(self.obs["eef_pos"])
        rot=xyz(rot_aa) if rot_aa is not None else (down_rotation(yaw) if yaw is not None else self.robot_state()["eef_aa"])
        clear=max(float(transit_z) if transit_z is not None else target[2]+retreat_dz,target[2]+.025,now[2])
        if clear>now[2]+.012:
            lift=now.copy();lift[2]=clear
            r=self._reach(lift,rot,1,"carry_up")
            if not r["ok"]:return r
        above=target.copy();above[2]=clear
        for phase,at in (("carry_across",above),("place_descend",target)):
            r=self._reach(at,rot,1,phase)
            if not r["ok"]:return r
        release=self._action(target,rot,-1,"release")
        if not release["issued"]:return release
        self._cargo=None
        retreat=self._action(target+[0,0,retreat_dz],rot,-1,"withdraw")
        return {**release,"ok":release["opening_m"]>.04,"withdrawn":retreat["ok"]}

    def place(self, track_id, container_id, avoid=(), reserve_slot=False, clearance_m=.09, drop_gap_m=.04, choice=None, resume=False):
        if not self.holding(track_id):return False
        anchor=self._anchors.get(container_id)
        if anchor is None:
            obj=self._instance(container_id,True)
            anchor=describe(obj) if obj is not None else None
        if not anchor:return False
        # The container is a static landmark until a new unobstructed observation contradicts it.
        cargo=self._cargo
        xy=xyz(anchor["center_xyz"])[:2].copy()
        lo,hi=xyz(anchor["min_xyz"]),xyz(anchor["max_xyz"])
        if avoid or reserve_slot:
            axis=int(np.argmax(hi[:2]-lo[:2]))
            first=next((self._landed[k] for k in avoid if k in self._landed),None)
            direction=-1. if first is None or first[axis]>=xy[axis] else 1.
            xy[axis]+=direction*.22*(hi[axis]-lo[axis])
        hand=xy+np.asarray(cargo["offset"])
        top=float(anchor["top_z"])
        self._event("v8_landing",self.names.get(track_id,""),track_id,container_id=container_id,
                    anchor_step=anchor["source_step"],container_xy=xy,hand_xy=hand,rim_z=top)
        reply=self.place_at(np.r_[hand,top],top+max(clearance_m+.04,.11),drop_gap_m,.09,cargo["rotation"])
        if reply["ok"]:self._landed[track_id]=xy
        return bool(reply["ok"])

    def _drawer_pose(self,model):
        return self.cal.pose_at(base.center(model.handle),-model.outward,np.cross(model.bar,-model.outward),
                                self.obs["eef_quat"],self.obs["gripper_qpos"])

    def _alternative_drawer_pose(self,model):
        """Select an observed patch of the front of the bar with clearance for an inclined hand."""
        points=base.points(model.handle)
        if len(points)<12:return None
        center=base.center(model.handle)
        offsets=(points-center)@model.bar
        cloud=base.rgbd_cloud(self.obs,[model.handle],stride=2)
        cloud=cloud[np.linalg.norm(cloud-center,axis=1)<.24]
        # Raise the wrist behind the fingers, leaving room in front of the cabinet.
        inward=-model.outward-np.array([0.,0.,.25])
        closing=np.cross(model.bar,inward)
        choices=[]
        for q in (.25,.75,.50):
            along=np.quantile(offsets,q)
            nearest=abs(offsets-along)
            patch=points[nearest<=np.quantile(nearest,.36)]
            exposed=patch[(patch-center)@model.outward>=np.quantile((patch-center)@model.outward,.65)]
            contact=np.median(exposed,axis=0)
            pose=self.cal.pose_at(contact,inward,closing,self.obs["eef_quat"],self.obs["gripper_qpos"])
            hits=0
            for distance in (0.,.025,.050,.075):
                sample=pose.copy()
                sample[:3,3]-=distance*pose[:3,2]
                hits+=int(base.hand_volume(cloud,sample,self.cal,self.cal.maximum_opening_m).sum())
            choices.append((hits,pose))
        return min(choices,key=lambda row:row[0])

    def pull_linear(self, handle_xyz, pull_dir_xy, approach_dist=.075, pull_dist=.18, steps=2, rot_aa=None):
        direction=np.asarray(pull_dir_xy,dtype=float)
        if direction.shape!=(2,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<.01 or type(steps) is not int or not 1<=steps<=5:
            return {"ok":False,"issued":False,"reason":"invalid pull vector or segment count"}
        axis=np.r_[direction/np.linalg.norm(direction),0.]
        handle=xyz(handle_xyz)
        if rot_aa is None:
            pose=self.cal.pose_at(handle,-axis,[0.,0.,1.],self.obs["eef_quat"],self.obs["gripper_qpos"])
            rot_aa=Rotation.from_matrix(pose[:3,:3]).as_rotvec()
        for phase,target,g in (("drawer_approach",handle+approach_dist*axis,-1),
                               ("drawer_contact",handle,-1),("drawer_close",handle,1)):
            r=self._reach(target,rot_aa,g,phase)
            if not r["ok"]:return r
        for part in range(1,steps+1):
            target=handle+pull_dist*part/steps*axis
            r=self._reach(target,rot_aa,1,"drawer_pull")
            if not r["ok"]:return r
        r=self.open_gripper()
        if r["ok"]:self._action(target+.045*axis,rot_aa,-1,"drawer_withdraw")
        return r

    def open_drawer(self, approach_m=.075, trial_m=.016, travel_m=.18, pull_steps=2, choice=None, mode="complete"):
        fitted=self._drawer_frame()
        if fitted is None:return False
        cabinet,model,handles=fitted
        h=model.handle
        self._remember("middle drawer handle",h,[o["id"] for o in handles],"height rank and front plane",
                       {"other_handle_ids":list(model.anchors),"anchor_queries":["lower drawer handle","upper drawer handle"],
                        "anchor_centers":[next(base.center(v) for v in handles if v["id"]==a) for a in model.anchors],
                        "outward_unit":model.outward,"front_plane_point":model.front_point,"cabinet_id":cabinet["id"]})
        pose=self._drawer_pose(model)
        alternative=self._alternative_drawer_pose(model)
        rotation=Rotation.from_matrix(pose[:3,:3]).as_rotvec()
        result=self.pull_linear(pose[:3,3],model.outward[:2],approach_m,travel_m,pull_steps,rotation)
        if result["ok"] or not result.get("phase","").startswith(("drawer_contact","drawer_approach")):
            return result["ok"]
        if alternative is None or self.max_turns-self.turns<5:return False
        # Withdraw on the measured cabinet normal before rotating the open hand or reobserving.
        at=xyz(self.obs["eef_pos"])
        withdrawn=self._reach(at+approach_m*model.outward,rotation,-1,"drawer_clear_failed_contact")
        if not withdrawn["ok"]:return False
        hits,option=alternative
        rot=Rotation.from_matrix(option[:3,:3]).as_rotvec()
        target=option[:3,3]
        raised=target+approach_m*model.outward+np.array([0.,0.,approach_m])
        self._event("drawer_geometry_recovery",track_id=h["id"],original_contact=pose[:3,3],
                    alternative_contact=target,visible_sweep_hits=hits,source_step=h.get("source_step"))
        if not self._reach(raised,rot,-1,"drawer_stage_above")["ok"]:return False
        return self.pull_linear(target,model.outward[:2],approach_m,travel_m,pull_steps,rot)["ok"]
