"""Replay one public RGB-D checkpoint. Does not load a model or a simulator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from basket_v5 import BasketSkillsMixin, depth_grid, fixed_prompt_points, geom, register_basin, support_model, survey_advice, wrist_camera

try:
    from skills_v2 import Skills
    from placement_v3 import depth_supported_basin
except ModuleNotFoundError as exc:
    if exc.name != 'skills_v2':raise
    from agent_rsi_v3.skills_v2 import Skills
    from agent_rsi_v3.placement_v3 import depth_supported_basin


class ReplaySkills(BasketSkillsMixin,Skills):
    """Reuse the real estimator and report; substitute saved public sensors only."""
    def __init__(self,obs,fixed,wrist):
        self.replayed=obs;self.fixed=fixed;self.wrist=wrist
        self.held,self.ik=None,None
        self.placed,self.ids={}, {'basket':fixed['id']}
        self.names={'basket':'basket'}

    @property
    def obs(self):return self.replayed

    def _track(self,tid,*args,**kwargs):return self.fixed if tid=='basket' else None

    def _scene(self,view='agentview',queries=None):
        return {'instances':self.wrist if view=='wrist' else [self.fixed]}

    def _event(self,*args,**kwargs):pass


def load_capture(folder):
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    obs=json.loads((folder/'public.json').read_text(encoding='utf-8'))
    if obs['step'] != manifest['step']:
        raise ValueError('RGB-D and segmentation steps differ')
    for name, digest in manifest['source_hashes'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Public frame checksum mismatch: '+name)
    with np.load(folder/'geometry.npz',allow_pickle=False) as geo:
        for field in ('depth','camera_intrinsics','camera_extrinsics'):
            obs[field]={cam:geo[field+'_'+cam] for cam in ('agentview','wrist')}
    fixed=[o for o in manifest['events']['agentview'] if o['label']=='basket']
    if len(fixed)!=1:
        raise ValueError('Replay needs one identified fixed-camera basket')
    fixed=dict(fixed[0]); key=fixed['key']
    with np.load(folder/'segmentation.npz',allow_pickle=False) as seg:
        fixed.update(points=seg[key+'_points'],mask=seg[key+'_mask'].astype(bool))
    return obs, fixed, manifest['events']['wrist']


def replay(folder):
    obs, fixed, wrist=load_capture(folder)
    camera=wrist_camera(obs)
    grid=depth_grid(obs['depth']['wrist'],obs['camera_intrinsics']['wrist'],camera)
    pts,source=fixed_prompt_points(obs,fixed)
    found,details=register_basin(grid,pts)
    old_rim=geom.basket_rim(fixed)
    world=grid[np.isfinite(grid).all(2)]
    stats=dict(step=obs['step'],wrist_basket_candidates=len(wrist),fixed_source=source,
               v3_fixed_rim=old_rim is not None,
               v3_depth_floor_without_robot_mask=depth_supported_basin(fixed,world,camera[:3,3],old_rim) is not None,
               v5=details,sites={})
    if found is None:
        return stats
    skills=ReplaySkills(obs,fixed,wrist)
    registered=skills._survey_sample('basket',fixed)
    stats['skills_entry_registered']=registered is not None
    stats['skills_entry_report']=skills.container_report('basket')
    fg=depth_grid(obs['depth']['agentview'],obs['camera_intrinsics']['agentview'],obs['camera_extrinsics']['agentview'])
    views=[(obs['camera_extrinsics']['agentview'][:3,3],fg[np.isfinite(fg).all(2)],pts),
           (camera[:3,3],world,found.lining)]
    stats['survey_advice']=survey_advice(found,views[1:],{'center'})
    stats['mouth_span_mm']=(np.ptp(found.rim[0],axis=0)*1000).round(1).tolist()
    stats['floor_seed_span_mm']=(np.ptp(found.floor[:,:2],axis=0)*1000).round(1).tolist()
    box=support_model(found,views)
    if box is not None:
        for radius in (.020,.026,.030,.035):
            b=support_model(found,views,radius)
            sites,counts=b.candidate_sites(radius)
            stats['sites'][radius]=dict(counts=counts,two=b.spot(radius,reserve_slot=True) is not None)
        # Directly distinguish search-grid spacing from a physical veto on this frame.
        b=support_model(found,views,.026)
        low,high=b.hull.min(0),b.hull.max(0)
        for pitch in (.002,.0005):
            xy=np.mgrid[low[0]:high[0]:pitch,low[1]:high[1]:pitch].reshape(2,-1).T
            xy=xy[b.margin(xy)>=.029]
            if len(xy) and b.unsafe_tree is not None:
                stats.setdefault('max_obstacle_clearance_mm',{})[pitch]=round(float(b.unsafe_tree.query(xy)[0].max()*1000),2)
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('public_capture',type=Path)
    print(json.dumps(replay(parser.parse_args().public_capture),indent=2))
