"""Sample a cylindrical object's equivalent placement yaws with its measured hand attachment."""
import numpy as np
from scipy.spatial.transform import Rotation
from .grasp_geometry import hand_volume,path_clear


class AttachedCan(tuple):
    def __new__(cls,offset,radius,below,above,rotation):
        obj=super().__new__(cls,(offset[:2],radius,below,above))
        obj.offset=offset.copy();obj.rotation=rotation.copy()
        return obj

    def offset_at(self,rotation):
        return rotation@self.rotation.T@self.offset

    def occupied(self,points,pose,start,end,broad):
        center=pose[:3,3]+self.offset_at(pose[:3,:3])
        return ((np.linalg.norm(points[:,:2]-center[:2],axis=1)<self[1])&
                (points[:,2]>pose[2,3]-self[2])&(points[:,2]<pose[2,3]+self[3]))


def release_alignment(box,preferred,sites,hand,transit_z,payload,cal,width,cloud,drop_gap,below_interval,reachable):
    """Keep the upright can's orientation about gravity free. The basket walls remain in every sweep."""
    centers=sorted((np.asarray(xy) for xy in sites),key=lambda xy:np.linalg.norm(xy-preferred))
    if not centers:return None
    points=np.asarray(cloud);lo=np.min(centers,axis=0)-.18;hi=np.max(centers,axis=0)+.18
    points=points[np.all((points[:,:2]>=lo)&(points[:,:2]<=hi),axis=1)]
    if not len(points):return None
    # Include the registered overhead measurement of the interior even when the live
    # side view cannot see the back of the hand or the far wall during insertion.
    if hasattr(box,"xyz"):points=np.vstack((points,box.xyz))
    # Coarse rotation search followed by smaller offsets around those orientations.
    angles=[0.,30.,-30.,60.,-60.,90.,-90.,120.,-120.,150.,-150.,180.]
    angles.extend(v for m in range(5,180,5) if m%30 for v in (m,-m))
    supports=[box.support_interval(site) for site in centers]
    for gap in np.unique(np.r_[np.arange(drop_gap,.024,.002),.024]):
        for angle in angles:
            spin=Rotation.from_euler("z",angle,degrees=True).as_matrix();orientation=spin@hand[:3,:3]
            offset=payload.offset_at(orientation)
            for site,heights in zip(centers,supports):
                if heights is None or gap+.5*np.ptp(below_interval)+heights[1]-heights[0]>.040:continue
                low=hand.copy();low[:3,:3]=orientation;low[:2,3]=site-offset[:2];low[2,3]=heights[1]+np.mean(below_interval)+gap
                if hand_volume(points,low,cal,cal.maximum_opening_m).any() or hand_volume(points,low,cal,width).any():continue
                if any(hand_volume(points,low,cal,j).any() for j in np.linspace(width,cal.maximum_opening_m,18)[1:-1]):continue
                over=low.copy();over[2,3]=transit_z
                if not path_clear(over,low,points,cal,width,payload=payload,protected=points):continue
                if reachable(over) and reachable(low):return site,over,float(gap),float(angle)
    return None
