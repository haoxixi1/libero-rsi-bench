"""Associate a closed gripper's carried rim with an earlier, unobstructed RGB-D surface."""
import numpy as np
from scipy.ndimage import distance_transform_edt, minimum_filter
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def source_frame(obs, target, geom):
    mask=geom.mask(target)
    if mask is None or not np.any(mask):return None
    depth=np.asarray(obs.get('depth',{}).get('agentview'),float).squeeze()
    if depth.shape!=mask.shape:return None
    xyz=geom.rgbd_cloud(obs,[{'mask':~mask}],stride=1)
    if len(xyz)<32:return None
    k=np.asarray(obs['camera_intrinsics']['agentview'],float)
    t=np.asarray(obs['camera_extrinsics']['agentview'],float)
    valid=np.isfinite(depth)&(depth>.02)&(depth<3.)
    return {'id':target['id'],'step':int(obs['step']),'camera':t.copy(),'k':k.copy(),
            'clear_depth':minimum_filter(np.where(valid,depth,0.),size=3,mode='constant'),
            'tree':cKDTree(xyz),'surface':xyz}

def associated(cloud,obs,target,others,guarded,source,contact,geom,pose,explicit=None):
    """Require source-camera free space, two measured transports and a visible current silhouette."""
    def empty():return np.zeros(len(cloud),dtype=bool)
    if not len(cloud) or source is None or contact is None or target['id']!=source['id']:return empty()
    normal=geom.mask(target)
    if normal is None or contact.get('eef_pose') is None:return empty()
    k=np.asarray(obs['camera_intrinsics']['agentview'],float);t=np.asarray(obs['camera_extrinsics']['agentview'],float)
    if not np.allclose(source['k'],k) or not np.allclose(source['camera'],t,atol=1e-6):return empty()
    current_pts=geom.points(target)
    if len(current_pts)<24:return empty()
    center=np.mean(np.quantile(current_pts,[.03,.97],axis=0),axis=0)
    hand=pose@np.linalg.inv(contact['eef_pose'])
    expected=(hand@np.r_[contact['center'],1.])[:3]
    if np.linalg.norm(expected-center)>.015 or center[2]-contact['center'][2]<.012:return empty()
    old=source['tree'];now=np.asarray(obs['depth']['agentview'],float).squeeze()
    if normal.shape!=now.shape:return empty()
    # Only local fixed-camera rays near the actually observed payload can be relabelled.
    near=np.linalg.norm(cloud-center,axis=1)<.112
    ids=np.flatnonzero(near & (cloud[:,2]>contact['support']+.014))
    if not len(ids):return empty()
    cam=(cloud[ids]-t[:3,3])@t[:3,:3]
    uv=cam[:,:2]/cam[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]
    pix=np.rint(uv).astype(int);u,v=pix.T
    ray=(cam[:,2]>.02)&(np.max(abs(pix-uv),axis=1)<.003)&(u>=0)&(u<now.shape[1])&(v>=0)&(v<now.shape[0])
    ids,u,v,z=ids[ray],u[ray],v[ray],cam[ray,2]
    if not len(ids):return empty()
    valid=(abs(now[v,u]-z)<.001)&(source['clear_depth'][v,u]>z+.010)
    valid&=(distance_transform_edt(~normal)[v,u]<=3.)
    for other in others:
        if other['id']==target['id']:continue
        m=geom.mask(other)
        if m is None or m.shape!=normal.shape:continue
        common=(m&normal).sum()
        alias=common>=.93*min(int(m.sum()),int(normal.sum())) and common>=.65*int((m|normal).sum())
        if other['id'] in guarded or not alias:
            valid&=distance_transform_edt(~m)[v,u]>2.
    ids=ids[valid]
    if not len(ids):return empty()
    # Invert wrist motion and independently invert observed bowl translation.
    # Both estimates must hit the old bowl surface with several neighboring depth samples.
    obj_before=cloud[ids]-center+contact['center']
    hand_before=(cloud[ids]-hand[:3,3])@hand[:3,:3]
    pitch=np.clip(np.median(z)/min(k[0,0],k[1,1]),.001,.006)
    radius=max(.004,1.65*pitch)
    ok=cKDTree(current_pts).query(cloud[ids])[0]<.018
    for prev in (obj_before,hand_before):
        nearest=old.query(prev,k=3)[0]
        ok&=(nearest[:,0]<radius)&(nearest[:,2]<radius+pitch)
    if explicit is not None and len(explicit):
        ok&=cKDTree(explicit).query(cloud[ids])[0]>.009
    removed=empty();removed[ids[ok]]=True
    return removed

def first_obstacles(start,goal,world,cal,jaw,payload,inflation,geometry):
    """Use the same swept poses as the group's collision checker on its retained external cloud."""
    delta=goal[:3,3]-start[:3,3]
    spin=Rotation.from_matrix(goal[:3,:3]@start[:3,:3].T).as_rotvec()
    n=max(2,int(np.ceil(max(np.linalg.norm(delta)/.012,np.linalg.norm(spin)/.16)))+1)
    for fraction in np.linspace(0,1,n)[1:]:
        pose=start.copy()
        pose[:3,3]+=fraction*delta
        pose[:3,:3]=Rotation.from_rotvec(fraction*spin).as_matrix()@start[:3,:3]
        finger=geometry.hand_volume(world,pose,cal,jaw,inflation)
        off,r,below,above=payload
        held=(np.linalg.norm(world[:,:2]-pose[:2,3]-off,axis=1)<r)&(world[:,2]>pose[2,3]-below)&(world[:,2]<pose[2,3]+above)
        if hasattr(payload,"occupied"):held=payload.occupied(world,pose,start,goal,held)
        selected=np.flatnonzero(finger|held)
        if len(selected):return float(fraction),[(world[i],"hand" if finger[i] else "payload") for i in selected[:4]]
    return None,[]
