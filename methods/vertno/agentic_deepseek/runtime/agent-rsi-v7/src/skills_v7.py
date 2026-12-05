"""Small adapters to the pinned manipulation stack. Options are invalidated by time or observation changes."""
import ast
from inspect import getsource
from textwrap import dedent
import numpy as np

SIGNATURES={
 "hand_state":(0,()), "recover_payload":(1,("track_id",)),
 "place_options":(2,("track_id","container_id","avoid","reserve_slot","clearance_m")),
 "place":(2,("track_id","container_id","avoid","reserve_slot","clearance_m","drop_gap_m","choice","resume")),
 "pick":(2,("track_id","kind","approach_m","lift_m","grasp_rank","choice")),
 "drawer_options":(0,("approach_m",)),
 "open_drawer":(0,("approach_m","trial_m","travel_m","pull_steps","choice","mode")),
 "advance_drawer":(0,()),
}

def adapted(fn,changes):
    """Apply reviewed edits to this pinned source only. Fail closed on source drift."""
    source=dedent(getsource(fn))
    for old,new in changes:
        if source.count(old)!=1:raise ValueError("V7 source anchor mismatch in "+fn.__name__+": "+old)
        source=source.replace(old,new)
    names={}
    exec(compile(source,"<v7:"+fn.__name__+">","exec"),fn.__globals__,names)
    return names[fn.__name__]

class SiteView:
    def __init__(self,box,xy):
        self.box=box
        self.xy=np.asarray(xy)
    def __getattr__(self,name):
        return getattr(self.box,name)
    def candidate_sites(self,footprint,occupied=()):
        sites,counts=self.box.candidate_sites(footprint,occupied)
        # Restrict the original orientation search to the chosen, newly remeasured site.
        near=[s for s in sites if np.linalg.norm(s[0]-self.xy)<=.006]
        return sorted(near,key=lambda s:np.linalg.norm(s[0]-self.xy))[:1],counts
    def spot(self,footprint,occupied=(),reserve_slot=False):
        sites,_=self.candidate_sites(footprint,occupied)
        if not sites:return None
        xy=sites[0][0]
        if reserve_slot and not occupied:
            all_sites,_=self.box.candidate_sites(footprint,occupied)
            if not any(np.linalg.norm(s[0]-xy)>=2*footprint+.006 for s in all_sites):return None
        return xy

def install():
    import skills_v2 as base
    import policy_v2, policy_review_v2 as review, skill_interface
    if getattr(policy_v2.Skills,"_v7_tools",False):return
    oldloop=review.literal_loop
    def literal_loop(node):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                and isinstance(node.func.value,ast.Name) and node.func.value.id=="skills"
                and node.func.attr in ("grasp_options","place_options","drawer_options")):
            return True
        return oldloop(node)
    review.literal_loop=literal_loop
    review.METHODS.update(SIGNATURES);review.SKILL_METHODS.update(SIGNATURES)
    skill_interface.PUBLIC_OPERATIONS+=tuple(k for k in SIGNATURES if k not in skill_interface.PUBLIC_OPERATIONS)

    open_drawer=adapted(base.Skills.open_drawer,[
        ("pre=translated(goal,approach_m*model.outward)",
         "goal=self._drawer_selected_goal(goal,handle,model)\n    if goal is None:return False\n    pre=translated(goal,approach_m*model.outward)"),
        ("before_opening=opening(self.obs)",
         "if getattr(self,'_v7_contact_offset',False):\n        reg=self._registered_drawer(self._scene())\n        if reg is None or not self._drawer_release_witness(reg[0][1],model,operation='before_alternative_close'):return False\n    before_opening=opening(self.obs)")])
    pull=adapted(base.Skills._pull_drawer,[
        ("self.pending.measured_drawer_pulls+=1","self.pending.measured_drawer_pulls+=1\n        if i==0:yield 'verified_trial'")])

    class Skills(policy_v2.Skills):
        _v7_tools=True
        def _event(self,kind,query="",track_id=None,**fields):
            if kind=="carry_obstacle_witness":
                self._v7_witness=(int(self.obs["step"]),fields)
            return super()._event(kind,query,track_id,**fields)
        def _move(self,goal,ignored=(),payload=None,protected_ids=(),*,phase="move",focus=None,kind=None):
            before=self.turns
            def execute(dest,items,tag):
                return super(Skills,self)._move(dest,items,payload,protected_ids,phase=tag,focus=focus,kind=kind)
            ok=execute(goal,ignored,phase)
            witness=getattr(self,"_v7_witness",None)
            if (ok or phase!="carry_up" or self.turns!=before or payload is None or not self.held or not witness
                    or witness[0]!=self.obs["step"] or not witness[1].get("points") or not self._available()):
                return ok
            start=base.measured_pose(self.obs);delta=goal[:3,3]-start[:3,3]
            if delta[2]<=.012 or np.linalg.norm(delta[:2])>.006:return False
            hits=np.array([v["xyz"] for v in witness[1]["points"]])
            away=start[:2,3]-hits[:,:2].mean(axis=0)
            if np.linalg.norm(away)<.001:return False
            away/=np.linalg.norm(away);tangent=np.array([-away[1],away[0]])
            guards=[self._track(t) for t in protected_ids]
            if any(o is None for o in guards):return False
            protected=np.vstack([base.points(o) for o in guards]) if guards else None
            cloud=self._motion_cloud(ignored)
            # A fresh collision check covers both pieces, including the attached volume.
            for side in (away,tangent,-tangent):
                via=start.copy();via[:2,3]+=.024*side;via[2,3]+=.5*delta[2]
                if not all(self._ok_path(via,cloud,payload,protected=protected)):continue
                if not all(self._ok_path(goal,cloud,payload,start=via,protected=protected)):continue
                self._event("v7_carry_detour",self.held.query,self.held.track_id,via_xyz=via[:3,3],goal_xyz=goal[:3,3])
                if not execute(via,ignored,"carry_detour"):return False
                obj=self._carried()
                return obj is not None and execute(goal,[obj],"carry_up_rejoin")
            return False
        def hand_state(self):
            step=int(self.obs["step"])
            state="unknown";owner=None
            if self.release_pending:
                state="release_pending";owner=self.release_pending
            elif self.held is not None:
                owner=self.held.track_id
                state="held" if self.holding(owner) else "uncertain"
            elif self.pending is not None:
                owner=self.pending.track_id
                state="drawer_attached" if getattr(self,"_v7_drawer_pause",None) else "uncertain"
            elif self.grip<0 and base.opening(self.obs)>=.066:state="empty"
            return {"state":state,"track_id":owner,"opening_m":float(base.opening(self.obs)),
                    "source_step":step,"macros_remaining":max(0,self.max_turns-self.turns)}

        def recover_payload(self,track_id):
            if self.held or self.release_pending or self.pending is None or self.pending.track_id!=track_id:
                return False
            if self.names.get(track_id)=="black bowl":return self.recover_grasp(track_id)
            return bool(self._recover_pending())

        def _remember_options(self,key,choices,bindings):
            step=int(self.obs["step"])
            records=getattr(self,"_v7_bindings",{})
            records={k:v for k,v in records.items() if v[0]==step}
            for i,(record,binding) in enumerate(zip(choices,bindings)):
                # Geometry, arguments and target participate in identity; divergent reads at
                # the same physics step cannot overwrite another option.
                from hashlib import sha256
                short=sha256(repr(binding).encode()).hexdigest()[:12]
                handle=f"{key}-{step}-{i}-{short}"
                record.update(choice=handle,source_step=step)
                records[handle]=(step,key,binding)
            self._v7_bindings=records
            return choices
        def _choice(self,key,choice):
            value=getattr(self,"_v7_bindings",{}).get(choice)
            if value and value[:2]==(int(self.obs["step"]),key):return value[2]
            return None
        def grasp_options(self,track_id,kind,approach_m=.055):
            values=[dict(x) for x in super().grasp_options(track_id,kind,approach_m)[:3]]
            args=[(track_id,kind,float(approach_m),int(x["rank"]),tuple(x["contact_xyz"])) for x in values]
            return self._remember_options("grasp",values,args)
        def pick(self,track_id,kind,approach_m=.055,lift_m=.032,grasp_rank=0,choice=None):
            if choice is not None:
                args=self._choice("grasp",choice)
                if not args or args[:3]!=(track_id,kind,float(approach_m)):return False
                grasp_rank=args[3]
            return super().pick(track_id,kind,approach_m,lift_m,grasp_rank)

        def _container(self,tid,obj,moving_id=None):
            box=super()._container(tid,obj,moving_id)
            selected=getattr(self,"_v7_dest",None)
            if box is not None and selected and (moving_id,tid)==selected[:2]:
                return SiteView(box,selected[-1])
            return box
        def _carry_across(self,goal,obj,payload,protected_ids):
            pose=base.measured_pose(self.obs)
            verified=getattr(self,"_v7_arrival",None)
            if (getattr(self,"_v7_resume",False) and verified is not None and self.held
                    and verified[:2]==(self.held.track_id,tuple(protected_ids))
                    and np.linalg.norm(verified[2]-pose[:3,3])<=.012
                    and base.residual(goal,self.obs)[0]<=base.POS_TOL
                    and base.residual(goal,self.obs)[1]<=base.ROT_TOL and self._carried() is not None):
                self._event("v7_carry_resume",self.held.query,self.held.track_id,status="revalidated",
                            position_error_m=base.residual(goal,self.obs)[0])
                return True
            ok=super()._carry_across(goal,obj,payload,protected_ids)
            if ok and self.held:
                self._v7_arrival=(self.held.track_id,tuple(protected_ids),base.measured_pose(self.obs)[:3,3].copy())
            return ok
        def place_options(self,track_id,container_id,avoid=(),reserve_slot=False,clearance_m=.032):
            if (not self.held or self.held.track_id!=track_id or self.release_pending or self._carried() is None
                    or not .025<=clearance_m<=.080):return []
            held=self.held;container=self._track(container_id);occupied=self._occupied(avoid)
            box=self._container(container_id,container,track_id) if container is not None else None
            if box is None or occupied is None:return []
            sites,counts=box.candidate_sites(held.radius,occupied)
            first=box.spot(held.radius,occupied,reserve_slot=reserve_slot)
            if first is None:
                self._event("v7_place_options",held.query,track_id,reason="no support for the requested capacity",counts=counts)
                return []
            available=[np.asarray(s[0]) for s in sites]
            if reserve_slot and not occupied:
                available=[s for s in available if any(np.linalg.norm(s-t)>=2*held.radius+.006 for t in available)]
            # Choose physically separated regions, ordered by distance from already covered sites.
            selected=[np.asarray(first)]
            for _ in range(2):
                if not available:break
                distance=[min(np.linalg.norm(s-t) for t in selected) for s in available]
                i=int(np.argmax(distance))
                if distance[i]<.024:break
                selected.append(available.pop(i))
            pose=base.measured_pose(self.obs);arrived=getattr(self,"_v7_arrival",None)
            z=max(pose[2,3],box.rim_z+held.below[1]+clearance_m)
            choices=[];bindings=[]
            for xy in selected:
                goal=pose.copy();goal[:2,3]=xy-held.offset[:2];goal[2,3]=z
                reachable=self.ik is not None and self.ik.feasible(goal,self.obs)
                if not reachable:continue
                can_resume=bool(arrived is not None and arrived[:2]==(track_id,(container_id,*avoid))
                    and np.linalg.norm(arrived[2]-pose[:3,3])<=.012 and base.residual(goal,self.obs)[0]<=base.POS_TOL)
                choices.append({"landing_xy_m":xy.tolist(),"transit_z_m":float(z),"route":"guarded lift and transit",
                    "endpoint_ik":True,"sweep":"rechecked during execution","release_checked":False,"can_resume":can_resume})
                bindings.append((track_id,container_id,tuple(avoid),bool(reserve_slot),float(clearance_m),tuple(xy.tolist())))
            self._event("v7_place_options",held.query,track_id,feasible_cells=counts.get("feasible"),
                        distinct_sites=len(selected),reachable_options=len(choices),choices=choices)
            return self._remember_options("site",choices,bindings)
        def place(self,track_id,container_id,avoid=(),reserve_slot=False,clearance_m=.032,drop_gap_m=.016,choice=None,resume=False):
            selection=None
            if choice is not None:
                selection=self._choice("site",choice)
                if not selection or selection[:-1]!=(track_id,container_id,tuple(avoid),bool(reserve_slot),float(clearance_m)):
                    return False
            self._v7_dest=selection;self._v7_resume=bool(resume)
            try:return super().place(track_id,container_id,avoid,reserve_slot,clearance_m,drop_gap_m)
            finally:self._v7_dest=None;self._v7_resume=False

        def observe_container(self,container_id,side="center"):
            start=int(self.obs["step"]);before=int(self.turns)
            views_before=self._registered_views(container_id)
            result=super().observe_container(container_id,side)
            views_after=self._registered_views(container_id)
            info={"requested_side":side,"start_step":start,"end_step":int(self.obs["step"]),
                  "macros_used":self.turns-before,"moved":self.turns>before,"floor_confirmed":bool(result),
                  "new_registered_view":bool(views_after-views_before)}
            self._event("v7_survey",self.names.get(container_id,""),container_id,**info)
            return result
        def _registered_views(self,tid):
            record=getattr(self,"_v5_baskets",{}).get(tid)
            return {tuple(np.round(v[0],4)) for v in record[2]} if record else set()

        def drawer_options(self,approach_m=.052):
            if self.pending is not None or self.held or self.grip>0 or not .035<=approach_m<=.075:return []
            scene=self._scene();handles=self._instances(scene,"drawer handle");cabs=self._instances(scene,"cabinet")
            if scene.get("step")!=int(self.obs["step"]) or scene.get("view")!="agentview":return []
            robot=base.public_panda_surface(np.asarray(self.obs["depth"]["agentview"]).squeeze().shape).render(self.obs)
            handles=base.geometry.drawer_reference_patches(handles,self.obs,robot)
            cabs=base.geometry.drawer_reference_patches(cabs,self.obs,robot)
            fits=[g for c in cabs if (g:=base.drawer_geometry(handles,c)) is not None]
            if len(fits)!=1:return []
            model=fits[0];h=model.handle
            goal=self.cal.pose_at(base.center(h),-model.outward,np.cross(model.bar,-model.outward),self.obs["eef_quat"],self.obs["gripper_qpos"])
            bar={**h,"registered_center":base.center(h)}
            alternate=self._alternative_drawer_contact(model,goal,bar)
            plans=[(0.,goal)]+([(alternate[1]["offset_on_bar_m"],alternate[0])] if alternate else [])
            checked=[];bindings=[]
            for offset,contact in plans:
                pre=base.translated(contact,approach_m*model.outward)
                if not all(self._ok_path(pre,self._motion_cloud(()))):continue
                if not all(self._ok_path(contact,self._motion_cloud([h]),start=pre)):continue
                checked.append({"offset_on_bar_m":float(offset),"pre_xyz":pre[:3,3].tolist(),
                                "contact_xyz":contact[:3,3].tolist(),"checked_on_current_frame":True})
                bindings.append((h["id"],float(approach_m),float(offset)))
            return self._remember_options("drawer",checked,bindings)
        def _drawer_selected_goal(self,goal,handle,model):
            selected=getattr(self,"_v7_drawer_choice",None);self._v7_contact_offset=False
            if selected is None:return goal
            if handle["id"]!=selected[0]:return None
            self._v7_contact_offset=abs(selected[2])>.001
            return base.translated(goal,selected[2]*model.bar)
        def _pull_drawer(self,*args):
            gen=pull(self,*args)
            try:
                next(gen)
                if self._v7_trial_only:
                    self._v7_drawer_pause=(gen,self.pending,int(self.obs["step"]),float(base.opening(self.obs)))
                    self._event("v7_drawer_trial","middle drawer handle",self.pending.track_id,verified=True)
                    return True
                next(gen)
            except StopIteration as done:return bool(done.value)
            raise RuntimeError("Unexpected extra drawer checkpoint")
        def open_drawer(self,approach_m=.052,trial_m=.016,travel_m=.180,pull_steps=None,choice=None,mode="complete"):
            if mode not in ("complete","trial") or getattr(self,"_v7_drawer_pause",None):return False
            selected=self._choice("drawer",choice) if choice is not None else None
            if choice is not None and (not selected or selected[1]!=float(approach_m)):return False
            self._v7_drawer_choice=selected;self._v7_trial_only=mode=="trial"
            try:return open_drawer(self,approach_m,trial_m,travel_m,pull_steps)
            finally:self._v7_drawer_choice=None;self._v7_trial_only=False
        def advance_drawer(self):
            state=getattr(self,"_v7_drawer_pause",None)
            if (not state or self.pending is not state[1] or int(self.obs["step"])!=state[2]
                    or abs(base.opening(self.obs)-state[3])>.004):return False
            self._v7_drawer_pause=None
            try:next(state[0])
            except StopIteration as done:return bool(done.value)
            raise RuntimeError("Unexpected drawer checkpoint")
    policy_v2.Skills=Skills
