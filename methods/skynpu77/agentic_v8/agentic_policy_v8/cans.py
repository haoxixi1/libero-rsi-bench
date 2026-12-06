"""RGB-D observations of cylindrical packages and the cloth-lined basket."""
import numpy as np
from scipy import ndimage


class CanScene:
    def __init__(self, obs):
        depth = np.asarray(obs['depth']['agentview']).squeeze()
        self.rows, self.cols = np.indices(depth.shape)
        k = np.array(obs['camera_intrinsics']['agentview'])
        t = np.array(obs['camera_extrinsics']['agentview'])
        rays = np.stack(((self.cols-k[0,2])/k[0,0], (self.rows-k[1,2])/k[1,1],
                         np.ones_like(depth)), axis=-1)
        self.cloud = (rays * depth[...,None]) @ t[:3,:3].T + t[:3,3]
        self.z = self.cloud[...,2]
        self.rgb = np.asarray(obs['images']['agentview']).astype(float)
        self.eef = np.array(obs['eef_pos'])
        r,g,b = self.rgb.transpose(2,0,1)
        self.blue = (b > r*1.45+3) & (b > g*1.13+2)
        self.green = (g > r*1.3+5) & (g > b*1.28+4)
        self.red = (r > g*1.5+6) & (r > b*1.35+4)
        # The dominant upward-facing surface at arm's reach estimates table height.
        dr,dc = np.gradient(self.cloud,axis=(0,1))
        normal = np.cross(dr,dc)
        self.up = np.abs(normal[...,2])/(np.linalg.norm(normal,axis=-1)+1e-12)
        reachable = np.linalg.norm(self.cloud[...,:2]-self.eef[:2],axis=-1)<0.85
        heights = self.z[(self.up>.95)&reachable&(self.z<self.eef[2]+.015)]
        if not len(heights):
            raise ValueError('No horizontal work surface')
        bins,edges = np.histogram(heights,bins=np.arange(heights.min()-.005,heights.max()+.009,.004))
        self.table = float(edges[bins.argmax()]+.002)

    def lids(self):
        # A can lid is a small, dark, approximately horizontal metal surface.
        mask = ((self.z>self.table+.05)&(self.z<self.table+.17)&(self.up>.74)
                &(np.ptp(self.rgb,axis=-1)<42)&(self.rgb.mean(axis=-1)<105))
        components,n=ndimage.label(mask,structure=np.ones((3,3)))
        result=[]
        for idx,window in enumerate(ndimage.find_objects(components),1):
            if window is None:continue
            local=components[window]==idx
            if not 12<=int(local.sum())<=1200:continue
            samples=self.cloud[window][local]
            ext=np.ptp(samples[:,:2],axis=0)
            if min(ext)<.016 or max(ext)>.115:continue
            center=(np.quantile(samples,.1,axis=0)+np.quantile(samples,.9,axis=0))/2
            lateral=np.linalg.norm(self.cloud[...,:2]-center[:2],axis=-1)
            side=(lateral<.049)&(self.z>self.table+.009)&(self.z<center[2]-.003)
            blue=int((side&self.blue).sum())
            green=int((side&self.green).sum())
            red=int((side&self.red).sum())
            result.append((center,blue,min(green,red),int(local.sum())))
        return result

    def find_can(self,name):
        choices=self.lids()
        ranked=sorted(choices,key=lambda x:x[1 if name=='soup' else 2],reverse=True)
        if not ranked or ranked[0][1 if name=='soup' else 2]<5:
            raise ValueError('Could not identify '+name+' from its lid and side label')
        return ranked[0][0]

    def carried(self,name,origin,gap):
        mask=self.blue if name=='soup' else self.green
        near=np.linalg.norm(self.cloud[...,:2]-self.eef[:2],axis=-1)<.065
        raised=near&(self.z>origin[2]+.02)&(np.abs(self.z-self.eef[2])<.13)
        count=int((raised&mask).sum())
        return bool(gap>.014 and count>=4),count

    def basket(self,point):
        h,w=self.z.shape
        u,v=np.clip(np.array(point,dtype=float),0,1000)/1000*[w-1,h-1]
        # Estimate the opening from the visible light fabric near the model's point.
        cloth=(np.ptp(self.rgb,axis=-1)<28)&(self.rgb.mean(axis=-1)>130)
        cloth&=(self.z>self.table+.025)&(self.z<self.table+.20)
        labs,_=ndimage.label(ndimage.binary_closing(cloth,iterations=2))
        choices=[]
        for i,sl in enumerate(ndimage.find_objects(labs),1):
            if sl is None:continue
            sel=labs[sl]==i
            if sel.sum()<180:continue
            dist=np.min((self.rows[sl][sel]-v)**2+(self.cols[sl][sel]-u)**2)
            if dist>(.22*w)**2:continue
            cloud=self.cloud[sl][sel]
            width=np.ptp(cloud[:,:2],axis=0)
            if np.min(width)<.065:continue
            choices.append((dist,cloud))
        if not choices:raise ValueError('Could not locate basket lining')
        pts=min(choices,key=lambda a:a[0])[1]
        xy=np.mean(np.quantile(pts[:,:2],[.07,.93],axis=0),axis=0)
        return np.r_[xy,np.quantile(pts[:,2],.95)]
