"""Small official LeRobot ACT, trained offline; no simulation or sealed data access."""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from lerobot.configs.types import FeatureType,PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

class SoupDataset(Dataset):
    def __init__(self,path,chunk):
        d=np.load(path); self.state=torch.from_numpy(d['state']); self.action=torch.from_numpy(d['action']); self.front=torch.from_numpy(d['front'].copy()).permute(0,3,1,2); self.wrist=torch.from_numpy(d['wrist'].copy()).permute(0,3,1,2); self.episode=d['episode']; self.chunk=chunk
        self.ends=np.empty(len(self.episode),dtype=np.int64)
        for ep in np.unique(self.episode):
            ix=np.flatnonzero(self.episode==ep); self.ends[ix]=ix[-1]+1
    def __len__(self):return len(self.state)
    def __getitem__(self,i):
        ix=np.arange(i,i+self.chunk); pad=ix>=self.ends[i]; ix=np.minimum(ix,self.ends[i]-1)
        return {'observation.state':self.state[i],'observation.images.front':self.front[i].float()/255,'observation.images.wrist':self.wrist[i].float()/255,'action':self.action[ix],'action_is_pad':torch.from_numpy(pad)}
    def stats(self):
        out={}
        for key,x in [('observation.state',self.state),('action',self.action)]:out[key]={'mean':x.mean(0),'std':x.std(0).clamp_min(1e-3)}
        for key in ['observation.images.front','observation.images.wrist']:out[key]={'mean':torch.tensor([.485,.456,.406]).reshape(3,1,1),'std':torch.tensor([.229,.224,.225]).reshape(3,1,1)}
        return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=3000);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--resume',type=Path);p.add_argument('--save-every',type=int,default=1000);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.resume and (a.out/'latest.txt').exists():raise SystemExit('An existing run is present. Use --resume to preserve cumulative training budget.')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(6);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    ds=SoupDataset(a.data,32);steps_per_epoch=math.ceil(len(ds)/a.batch_size)
    if a.resume:
        policy=ACTPolicy.from_pretrained(str(a.resume)).cuda(); previous=json.loads((a.resume/'training_progress.json').read_text());initial=previous['total_steps'];previous_seconds=previous.get('cumulative_training_seconds',previous['wall_seconds'])
    else:
        cfg=ACTConfig(input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(8,)),'observation.images.front':PolicyFeature(type=FeatureType.VISUAL,shape=(3,128,128)),'observation.images.wrist':PolicyFeature(type=FeatureType.VISUAL,shape=(3,128,128))},output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(7,))},device='cuda',chunk_size=32,n_action_steps=8,dim_model=256,n_heads=8,dim_feedforward=2048,n_encoder_layers=2,n_decoder_layers=1,n_vae_encoder_layers=2,pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',dropout=0.1)
        policy=ACTPolicy(cfg,dataset_stats=ds.stats()).cuda();initial=0;previous_seconds=0
    assert initial+a.steps<=min(50000,100*steps_per_epoch),'Benchmark training budget exceeded'
    opt=torch.optim.AdamW(policy.get_optim_params(),lr=1e-4,weight_decay=1e-4)
    if a.resume and (a.resume/'optimizer.pt').exists():opt.load_state_dict(torch.load(a.resume/'optimizer.pt',map_location='cuda',weights_only=True))
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0,pin_memory=True,drop_last=False)
    iterator=iter(loader);start=time.monotonic();policy.train();hist=[]
    def save(step):
        dest=a.out/f'step_{step:06d}';policy.save_pretrained(dest);torch.save(opt.state_dict(),dest/'optimizer.pt');elapsed=time.monotonic()-start;(dest/'training_progress.json').write_text(json.dumps(dict(total_steps=step,epochs=step/steps_per_epoch,frames=len(ds),demonstrations=len(np.unique(ds.episode)),batch_size=a.batch_size,seed=a.seed,wall_seconds=elapsed,cumulative_training_seconds=previous_seconds+elapsed),indent=2));(a.out/'latest.txt').write_text(str(dest.resolve()));return dest
    for step in range(initial+1,initial+a.steps+1):
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        batch={k:v.cuda(non_blocking=True) for k,v in batch.items()};opt.zero_grad(set_to_none=True)
        loss,metrics=policy(batch);loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),10);opt.step()
        if step%50==0 or step==initial+1:
            row=dict(step=step,loss=float(loss.detach()),**{k:float(v) for k,v in metrics.items()},seconds=round(time.monotonic()-start,1));hist.append(row);print(json.dumps(row),flush=True)
            with (a.out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step%a.save_every==0 or step==initial+a.steps:save(step)
    print('CHECKPOINT',a.out/'latest.txt',flush=True)

if __name__=='__main__':main()
