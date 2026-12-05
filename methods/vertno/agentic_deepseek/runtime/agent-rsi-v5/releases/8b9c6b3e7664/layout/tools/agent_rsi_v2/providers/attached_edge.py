"""Condition radius outlier removal on an already measured, attached object's silhouette."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .grasp_geometry import mask,points


def retained_obstacles(cloud,obs,target,others,center,radius,bottom,top,prior=None,protected=None):
    """Return a mask in cloud order. Only original fixed-camera depth rays may be removed."""
    keep=np.ones(len(cloud),dtype=bool)
    segmentation=mask(target);surface=points(target)
    if segmentation is None or not segmentation.any() or len(surface)<24 or not len(cloud):return keep
    depth=np.asarray(obs["depth"]["agentview"]).squeeze()
    if depth.shape!=segmentation.shape:return keep
    camera=np.asarray(obs["camera_extrinsics"]["agentview"]);k=np.asarray(obs["camera_intrinsics"]["agentview"])
    # An independently confirmed hold supplies the envelope in world coordinates.
    local=(np.linalg.norm(cloud[:,:2]-center[:2],axis=1)<=radius+.003)&(cloud[:,2]>=bottom-.003)&(cloud[:,2]<=top+.003)
    indices=np.flatnonzero(local)
    if not len(indices):return keep
    camera_pts=(cloud[indices]-camera[:3,3])@camera[:3,:3]
    valid=camera_pts[:,2]>.02
    indices=indices[valid];camera_pts=camera_pts[valid]
    if not len(indices):return keep
    uv=camera_pts[:,:2]/camera_pts[:,2,None]*[k[0,0],k[1,1]]+k[:2,2]
    pixels=np.rint(uv).astype(int);u,v=pixels.T
    on_ray=(u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])&(np.abs(uv-pixels).max(1)<.003)
    indices=indices[on_ray];u=u[on_ray];v=v[on_ray];z=camera_pts[on_ray,2]
    if not len(indices):return keep
    edge=distance_transform_edt(~segmentation)[v,u]
    eligible=(edge>0)&(edge<=2)&np.isfinite(depth[v,u])&(abs(depth[v,u]-z)<.001)
    # Guard named neighbours before outlier removal. The protected cloud is also
    # still passed intact to the swept hand and payload collision checks.
    for obj in others:
        if obj.get("id")==target.get("id"):continue
        other=mask(obj)
        if other is not None and other.shape==depth.shape and other.any():
            eligible&=distance_transform_edt(~other)[v,u]>2
    if (prior is not None and np.allclose(camera,prior["camera"],atol=1e-6)
            and np.allclose(k,prior["intrinsics"]) and prior["depth"].shape==depth.shape):
        # A static witnessed foreground ray is a stronger observation than a sparse cloud.
        old=prior["depth"][v,u];eligible&=np.isfinite(old)&(np.abs(old-depth[v,u])>=.008)
    indices=indices[eligible]
    if not len(indices):return keep
    q=cloud[indices];close=cKDTree(surface).query(q)[0]<=.015
    if protected is not None and len(protected):close&=cKDTree(protected).query(q)[0]>.015
    # k=2 counts the queried point once. Its second neighbour is the nearest other
    # point. Duplicates, a thin wire, a second surface ray, or a neighbour all veto.
    nearest=cKDTree(cloud).query(q,k=2)[0][:,1]
    keep[indices[close&(nearest>.015)]]=False
    return keep
