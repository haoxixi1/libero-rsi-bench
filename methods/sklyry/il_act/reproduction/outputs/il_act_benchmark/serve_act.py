"""A task-specific official ACT served through the unchanged benchmark protocol."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work/libero-rsi-bench'))
from harness.policy_protocol import BasePolicy,PolicyHTTPServer
from lerobot.policies.act.modeling_act import ACTPolicy

def state_for_act(state):
    state=np.asarray(state,dtype=np.float32).copy();angle=float(np.linalg.norm(state[3:6]))
    if state[3]<0 and angle>1e-8:state[3:6]*=(angle-2*np.pi)/angle
    return state

class TaskACTPolicy(BasePolicy):
    policy_id='act_il_four_models';family='il';control_mode='osc_delta_eef'
    def __init__(self,checkpoint,task_key):
        torch.set_num_threads(2);self.task_key=task_key;self.policy=ACTPolicy.from_pretrained(str(checkpoint)).cuda().eval()
    def reset(self,task_meta):
        assert task_meta.get('task_key')==self.task_key
        self.policy.reset()
    @torch.inference_mode()
    def act(self,obs_dict):
        batch={'observation.state':torch.tensor(state_for_act(obs_dict['state']),dtype=torch.float32,device='cuda').unsqueeze(0)}
        for dest,source in [('front','agentview'),('wrist','wrist')]:
            im=Image.fromarray(np.asarray(obs_dict['images'][source],dtype=np.uint8)).resize((128,128),Image.Resampling.BILINEAR)
            batch['observation.images.'+dest]=torch.from_numpy(np.array(im)).permute(2,0,1).float().div(255).unsqueeze(0).cuda()
        # select_action computes once and pops its queue for the next seven calls.
        # Sending those same eight actions together changes transport only.
        actions=torch.stack([self.policy.select_action(batch)[0] for _ in range(self.policy.config.n_action_steps)])
        return actions.clamp(-1,1).cpu().tolist(),{}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args()
    server=PolicyHTTPServer(TaskACTPolicy(a.checkpoint,a.task),host='127.0.0.1',port=a.port);print('ACT server ready:',server.url,flush=True);server.serve_forever()
if __name__=='__main__':main()
