"""Use measured finger and object surfaces when an identified can occludes the wrist."""
import numpy as np
from scipy.spatial import cKDTree

import skills_v2 as base
from basket_v5 import depth_grid, wrist_camera


def at_can_surface(xyz, target, other_objects):
    """Require close agreement with the independently measured can, including its cylindrical bounds."""
    fixed=base.points(target)
    fit=base.cylinder_fit(fixed)
    if fit is None or len(xyz)<20:
        return False, {}
    low, high=np.quantile(fixed[:,2],[.02,.98])
    radial=np.linalg.norm(xyz[:,:2]-fit.xy,axis=1)
    close=cKDTree(fixed).query(xyz)[0]<=.008
    inside=(radial<=fit.radius+.006)&(xyz[:,2]>=low-.006)&(xyz[:,2]<=high+.006)
    skin=(abs(radial-fit.radius)<=.006)|(abs(xyz[:,2]-high)<=.005)
    supported=inside&close
    other_hits=0
    for obj in other_objects:
        if obj['id']==target['id'] or len(base.points(obj))<5:
            continue
        other_hits+=np.count_nonzero(cKDTree(base.points(obj)).query(xyz)[0]<=.009)
    detail=dict(in_gap_pixels=len(xyz),matched_fixed_pixels=int(supported.sum()),
                cylindrical_surface_pixels=int((supported&skin).sum()),other_surface_pixels=int(other_hits))
    valid=(other_hits==0 and supported.mean()>=.80 and (supported&skin).sum()>=12
           and np.linalg.norm(np.ptp(xyz[supported],axis=0))>=.008)
    return bool(valid),detail


def probe_ready(pre, closed, diameter, expected, pose_error, angle, blind):
    if not blind or pre is None or pre.get('count',0)<16 or not pre.get('confirmed'):
        return False
    before=np.asarray(pre['joints'],float);now=np.asarray(closed,float)
    if before.shape!=(2,) or now.shape!=(2,) or not np.all(np.isfinite([*before,*now,diameter,expected,pose_error,angle])):
        return False
    width=float(abs(now[0]-now[1]))
    return bool(.019<diameter<.077 and abs(diameter-expected)<=.006 and abs(width-diameter)<=.005
                and min(abs(before)-abs(now))>=.001 and abs(before[0]-before[1])-width>=.005
                and 0<=pose_error<=base.POS_TOL and 0<=angle<=base.ROT_TOL)


def fixed_surface(obs, obj):
    surface=base.points(obj)
    if len(surface)<48:
        return np.empty((0,3))
    robot=base.public_panda_surface(np.asarray(obs['depth']['agentview']).squeeze().shape).render(obs)
    surface=surface[~base.self_matches(obs,surface,robot)]
    if len(surface)>192:
        surface=surface[np.linspace(0,len(surface)-1,192,dtype=int)]
    return surface


def followed(event):
    """Independently remeasure the before/after surfaces, jaw width and motion; return hanging-height interval."""
    proof=event.get('can_follow',{})
    if (event.get('query') not in base.PACKAGES or not event.get('track_id') or
            proof.get('source_id')!=proof.get('raised_id') or not proof.get('source_id') or
            not event.get('same_id') or proof.get('source_camera')!='agentview' or
            event.get('closed_wrist') is not None or event.get('wrist_between') is False or
            proof.get('source_step',0)>=event.get('step',0)):
        return None
    if not probe_ready(proof.get('open'),proof.get('closed_joints'),proof.get('diameter',0),proof.get('expected',0),
                       proof.get('pose_error',1),proof.get('angle',1),proof.get('gap_pixels')==0):
        return None
    surfaces=[np.asarray(proof.get(k,[]),float) for k in ('before_xyz','after_xyz')]
    if any(a.ndim!=2 or a.shape[1]!=3 or not 48<=len(a)<=192 or not np.isfinite(a).all() for a in surfaces):
        return None
    a,b=surfaces
    hand=np.asarray(event['eef_after_xyz'])-event['eef_before_xyz']
    raw=np.asarray(event['object_after_xyz'])-event['object_before_xyz']
    height=np.quantile(b[:,2],[.03,.15,.5,.85,.97])-np.quantile(a[:,2],[.03,.15,.5,.85,.97])
    disp=np.mean(np.quantile(b,[.03,.97],axis=0)-np.quantile(a,[.03,.97],axis=0),axis=0)
    prior=float(np.quantile(a[:,2],.03));support=event['table_z_m'];jaw=event['opening_m']
    if not (.015<=hand[2]<=.05 and raw[2]>=.015 and disp[2]>=.015 and
            np.linalg.norm(raw-hand)<=.020 and np.linalg.norm(disp-hand)<=.015 and
            np.min(height)>=.010 and np.max(abs(height-hand[2]))<=.018 and
            -.008<=prior-support<=.025 and abs(jaw-proof['diameter'])<=.005 and
            abs(jaw-abs(np.subtract(*proof['closed_joints'])))<=.004):
        return None
    # Independent fixed-camera clouds must follow the hand across their surfaces in both directions.
    for x,y in ((a+hand,b),(b-hand,a)):
        if np.mean(cKDTree(y).query(x)[0]<=.008)<.65:
            return None
    z=event['eef_after_xyz'][2]
    bottom=support+np.asarray([height[0],disp[2],raw[2]])
    interval=(float(z-max(bottom)-.006),float(z-min(bottom)+.006))
    return interval if -.018<=interval[0]<=interval[1]<=.16 else None


def install_measured_lift():
    import process_eval
    old=process_eval.lift
    def lift(event):
        if event.get('evidence_mode')!='occluded_can_follow':
            return old(event)
        band=followed(event)
        recorded=event.get('below_interval_m')
        if band is None or recorded is None or event.get('contact_verified') is not True:
            return process_eval.UNKNOWN
        return process_eval.PASS if np.allclose(band,recorded,atol=.0003,rtol=0) else process_eval.FAIL
    process_eval.lift=lift


class CanGripSkillsMixin:
    def _event(self,kind,query='',track_id=None,**fields):
        # The inherited observer also emits the zero-pixel verdict. Publish one corrected record after inspection.
        if kind=='wrist_geometry' and getattr(self,'_reading_can_gap',False):
            self._can_gap_fields=fields
            return
        return super()._event(kind,query,track_id,**fields)

    def _check_wrist(self,query,tracked):
        if query not in base.PACKAGES or not isinstance(self.ik,base.PandaIK):
            return super()._check_wrist(query,tracked)
        self._reading_can_gap=True
        self._can_gap_fields={}
        try:
            result=super()._check_wrist(query,tracked)
        finally:
            self._reading_can_gap=False
        fields=self._can_gap_fields;ev=fields.get('evidence',{});step=int(self.obs['step'])
        count=ev.get('in_gap_pixels')
        tid=tracked['id'] if tracked is not None else None
        if count==0:
            result=None
            fields['reason']='both calibrated fingers visible; no wrist depth sample in the inner pad volume'
        elif result is False and count and tracked is not None and not ev.get('wrist_candidates'):
            wrist=self._scene('wrist',('can','carton'))
            if not wrist['instances'] and self.names.get(tid) in (None,query) and tid in self.ids.values():
                volume,_=base.wrist_pad_observation(self.obs,base.measured_pose(self.obs),self.cal)
                intrinsics=self.obs['camera_intrinsics']
                xy=depth_grid(self.obs['depth']['wrist'],intrinsics.get('robot0_eye_in_hand',intrinsics.get('wrist')),wrist_camera(self.obs))
                ok,new=at_can_surface(xy[volume],tracked,self._scene()['instances'])
                ev.update(new)
                if ok:
                    result=True
                    fields['reason']='measured wrist gap surface uniquely overlaps the registered fixed-camera can in 3D'
        if self.grip<0:
            self._open_can_gap={'id':tid,'step':step,'confirmed':result is True,'count':int(ev.get('matched_fixed_pixels',
                                  int((count or 0)*ev.get('target_fraction_of_all_gap_depth',0)))),
                                'joints':np.asarray(self.obs['gripper_qpos']).tolist()}
        fields['wrist_between']=result
        super()._event('wrist_geometry',query,tid,**fields)
        return result

    def _verify_pick(self,track_id,kind,query,at_contact,goal,source,width,pre_wrist,support,prior_gap,lift_m,rim=None):
        inherited=super()._verify_pick
        args=(track_id,kind,query,at_contact,goal,source,width,pre_wrist,support,prior_gap,lift_m,rim)
        if kind!='can' or pre_wrist is not True or not isinstance(self.ik,base.PandaIK):
            return inherited(*args)
        pose=base.measured_pose(self.obs)
        _,e=base.wrist_pad_observation(self.obs,pose,self.cal)
        if e.get('in_gap_pixels')!=0:
            return inherited(*args)
        now=self._track(track_id,expected=base.position(at_contact))
        if now is None or now['id']!=at_contact['id']:
            return inherited(*args)
        fit=base.cylinder_fit(base.points(now));pre=getattr(self,'_open_can_gap',None)
        err,ang=base.residual(goal,self.obs);q=np.asarray(self.obs['gripper_qpos'])
        if (fit is None or not pre or pre['id']!=now['id'] or pre['step']>=int(self.obs['step']) or
                not probe_ready(pre,q,2*fit.radius,width,err,ang,True)):
            return inherited(*args)
        self._check_wrist(query,now)
        obs=self.obs
        initial=fixed_surface(obs,now)
        if len(initial)<48:
            return self._gap(query,'insufficient fixed-camera surface for a guarded can lift','S3',track_id,[now])
        ref=base.carry_reference(obs,now,support)
        ref.update(id=track_id,eef_pose=pose.copy(),aliases={})
        self.carry_surface_reference=ref
        self._event('grip_observation',query,track_id,source=source,expected_width_m=width,pre_wrist=True,
                    closed_wrist=None,opening_m=base.opening(obs),contact=None,can_test_pending=True)
        # Preserve the measured payload and the full hands and obstacle sweep, including neighbouring objects.
        center=base.position(now)
        payload=(fit.xy-pose[:2,3],fit.radius+fit.uncertainty,max(.001,pose[2,3]-support),
                 max(.003,float(np.quantile(initial[:,2],.98))-pose[2,3]))
        proof=dict(open=pre,closed_joints=q.tolist(),diameter=2*fit.radius,expected=width,pose_error=err,angle=ang,
                   gap_pixels=0,source_step=int(obs['step']),source_id=now['id'],source_camera='agentview',before_xyz=initial.tolist())
        lift_goal=base.translated(pose,np.array([0.,0.,min(lift_m,.035)]))
        if not self._move(lift_goal,[now],payload,phase='can_test_lift',focus=track_id):
            return False
        raised_pose=base.measured_pose(self.obs)
        raised=self._track(track_id,expected=center+raised_pose[:3,3]-pose[:3,3])
        if raised is None:
            return self._gap(query,'fixed camera lost the can during the short lift','S3',track_id)
        w=self._check_wrist(query,raised)
        proof.update(raised_id=raised['id'],after_xyz=fixed_surface(self.obs,raised).tolist())
        ev=dict(step=int(self.obs['step']),query=query,track_id=track_id,can_follow=proof,closed_wrist=None,
                evidence_mode='occluded_can_follow',wrist_between=w,same_id=raised['id']==now['id'],
                eef_before_xyz=pose[:3,3].tolist(),eef_after_xyz=raised_pose[:3,3].tolist(),
                object_before_xyz=center.tolist(),object_after_xyz=base.position(raised).tolist(),
                table_z_m=support,source_bottom_z=float(np.quantile(initial[:,2],.03)),opening_m=base.opening(self.obs))
        band=followed(ev)
        ev.pop('step');ev.pop('query');ev.pop('track_id')
        self._event('lift',query,track_id,**ev,below_interval_m=band,contact_verified=band is not None)
        if band is None:
            return self._gap(query,'the fixed camera did not confirm a matching rise of the measured can surfaces',
                             'S3',track_id,[raised],{'closed_wrist':None,'wrist_lifted':w})
        offset=base.position(raised)-raised_pose[:3,3]
        self.held=base.Held(track_id,query,kind,offset,max(base.footprint(raised),fit.radius+fit.uncertainty),band,
                            max(.003,np.quantile(base.points(raised)[:,2],.97)-raised_pose[2,3]+.004),
                            base.opening(self.obs),raised_pose[:3,:3].copy())
        self.hold_verified=True
        self.expected[track_id]=base.position(raised)
        return True
