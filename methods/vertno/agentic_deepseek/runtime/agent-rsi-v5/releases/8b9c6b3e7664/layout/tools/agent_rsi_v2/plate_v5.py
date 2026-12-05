"""Retain a measured support surface when nearer objects temporarily hide its edge."""
import numpy as np
from scipy.spatial import cKDTree

def plate_reference(obs,obj,geom):
    live=geom.container_geometry(obj);points=geom.points(obj)
    if live is None or live.support_z is None or len(points)<48:return None
    k=np.asarray(obs["camera_intrinsics"]["agentview"],float)
    t=np.asarray(obs["camera_extrinsics"]["agentview"],float)
    return dict(id=obj["id"],step=int(obs["step"]),box=live,points=points.copy(),tree=cKDTree(points),
                xy=(live.hull.min(0)+live.hull.max(0))*.5,camera=t.copy(),k=k.copy())

def registered_plate(reference,obs,obj,geom):
    if reference is None or obj is None or obj.get('id')!=reference['id']:return None,{}
    source=reference['points']; live=geom.points(obj); depth=np.asarray(obs['depth']['agentview'],float).squeeze()
    k=np.asarray(obs['camera_intrinsics']['agentview'],float);t=np.asarray(obs['camera_extrinsics']['agentview'],float)
    if len(live)<32 or depth.ndim!=2 or not np.allclose(k,reference['k']) or not np.allclose(t,reference['camera'],atol=1e-6):
        return None,{'reason':'calibration_or_current_surface_missing'}
    q=(source-t[:3,3])@t[:3,:3]
    uv=np.rint(q[:,:2]/q[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]).astype(int)
    u,v=uv.T
    valid=(q[:,2]>.02)&(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
    if not valid.all():return None,{'reason':'source_outside_camera'}
    current=depth[v,u]; delta=current-q[:,2]
    adequate=np.isfinite(current)&(current>.02)&(current<3.)
    same=adequate&(abs(delta)<=.004)
    empty=adequate&(delta>.005)
    hidden=adequate&(delta<-.004)
    origin=reference['xy']
    sector=(source[:,0]>origin[0]).astype(int)*2+(source[:,1]>origin[1])
    visible=np.bincount(sector[same],minlength=4)
    # The full outline and its rising edge anchor XY. A uniformly flat tabletop alone is insufficient.
    rim=reference['box'].margin(source[:,:2])<.010
    boundary=np.bincount(sector[same&rim],minlength=4)
    correspondence=reference['tree'].query(live)[0]<.004
    info={'source_step':reference['step'],'old_rays':len(source),'same':int(same.sum()),'nearer':int(hidden.sum()),
          'vacated':int(empty.sum()),'visible_quadrants':visible.tolist(),'rim_quadrants':boundary.tolist(),
          'current_surface_matches':int(correspondence.sum()),'current_points':len(live)}
    if (empty.any() or not adequate.all() or same.sum()<max(48,.35*len(source)) or min(visible)<5
            or min(boundary)<2 or correspondence.mean()<.88):
        return None,dict(info,reason='stationary_surface_unconfirmed')
    return reference['box'],info

class PlateSkillsMixin:
    def _remember(self,query,obj,ids,method,evidence):
        answer=super()._remember(query,obj,ids,method,evidence)
        if query=='plate' and answer and self.held is None and obj.get('mask') is not None:
            from skills_v2 import geometry
            obs=self.obs
            if all(k in obs for k in ('depth','camera_intrinsics','camera_extrinsics')):
                ref=plate_reference(obs,obj,geometry)
                if ref is not None:self._v5_plate=ref
        return answer

    def _container(self,tid,obj,moving_id=None):
        current=super()._container(tid,obj,moving_id)
        if self.names.get(tid)!='plate' or obj is None:return current
        ref=getattr(self,'_v5_plate',None)
        if ref is None:return current
        from skills_v2 import geometry
        key=(int(self.obs['step']),tid,obj.get('id'))
        cached=getattr(self,'_v5_plate_check',None)
        if cached is None or key!=cached[0]:
            carried,why=registered_plate(ref,self.obs,obj,geometry)
            self._v5_plate_check=cached=(key,carried)
            if why.get('vacated',0)>0:
                self._v5_plate=None
            if why.get('nearer') or why.get('vacated'):
                self._event('support_registration',self.names[tid],tid,
                            status='retained' if carried is not None else 'unconfirmed',**why)
        return cached[1] if cached[1] is not None else current
