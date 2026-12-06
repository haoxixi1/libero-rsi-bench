"""Estimate a cabinet pull from the visible stack of metal handles and RGB-D."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


def drawer_pose(obs, click):
    im = np.asarray(obs["images"]["agentview"], dtype=np.int16)
    depth = np.asarray(obs["depth"]["agentview"]).squeeze()
    height, width = depth.shape
    u, v = np.rint(np.asarray(click) * [(width-1)/1000, (height-1)/1000]).astype(int)
    yy, xx = np.indices(depth.shape)
    k = np.asarray(obs["camera_intrinsics"]["agentview"])
    t = np.asarray(obs["camera_extrinsics"]["agentview"])
    sensor = np.stack(((xx-k[0,2])*depth/k[0,0], (yy-k[1,2])*depth/k[1,1], depth), axis=-1)
    cloud = sensor @ t[:3,:3].T + t[:3,3]
    region = ((xx-u)/(0.25*width))**2 + ((yy-v)/(0.3*height))**2 < 1
    intensity = im.mean(axis=2)
    metal = (np.ptp(im,axis=2)<12) & (intensity>36) & (intensity<145)
    valid = (depth>0) & np.isfinite(depth) & region
    points = cloud[metal & valid]
    if len(points)<35:
        raise ValueError("Too few handle pixels")
    # Find three equally spaced height bands, requiring their horizontal centers to align.
    bins = np.arange(points[:,2].min()-.005, points[:,2].max()+.01, .003)
    hist, edges = np.histogram(points[:,2],bins)
    smooth = gaussian_filter1d(hist.astype(float),1)
    peaks = find_peaks(smooth, prominence=2, distance=5)[0]
    levels = []
    for p in peaks:
        band = points[np.abs(points[:,2] - (edges[p]+.0015)) < .009]
        if len(band)>=12:
            levels.append((np.median(band,axis=0),band))
    candidates=[]
    for a,(pa,_) in enumerate(levels):
        for b,(pb,band) in enumerate(levels[a+1:],a+1):
            for pc,_ in levels[b+1:]:
                ab,bc=pb[2]-pa[2],pc[2]-pb[2]
                if min(ab,bc)<.03 or max(ab,bc)>.12 or abs(ab-bc)>.017:
                    continue
                alignment=np.linalg.norm(pa[:2]-pb[:2])+np.linalg.norm(pc[:2]-pb[:2])
                if alignment>.08:
                    continue
                score=alignment+2*abs(ab-bc)
                candidates.append((score,pb,band))
    if not candidates:
        raise ValueError("Could not resolve three aligned handles")
    _,center,band=min(candidates,key=lambda item:item[0])
    band=band[np.linalg.norm(band[:,:2]-center[:2],axis=1)<.075]
    center=np.median(band,axis=0)
    _,_,axes=np.linalg.svd(band[:,:2]-center[:2],full_matrices=False)
    along=axes[0]
    outward=np.array([-along[1],along[0],0.])
    # The cabinet's side of the bar has more wood-panel returns than its open side.
    delta=cloud-center
    side=delta@outward
    strip=valid & (np.abs(delta[:,:,:2]@along)<.055) & (np.abs(delta[:,:,2])<.042)
    front_count=np.count_nonzero(strip & (side>.012)&(side<.10))
    back_count=np.count_nonzero(strip & (side<-.012)&(side>-.10))
    if front_count>back_count:
        outward=-outward
    inward=-outward
    current_rot=Rotation.from_quat(obs["eef_quat"])
    choices=[]
    for up in ([0.,0.,1.],[0.,0.,-1.]):
        rot=Rotation.from_matrix(np.column_stack((np.cross(up,inward),up,inward)))
        choices.append(rot)
    rotation=min(choices,key=lambda r:(r*current_rot.inv()).magnitude())
    return center,outward,rotation.as_rotvec()
