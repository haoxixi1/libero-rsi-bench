"""Prepare only the benchmark-approved soup task from pinned HF parquet shards."""
from __future__ import annotations
import argparse, io, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--size',type=int,default=128)
    a=p.parse_args(); selection=json.loads((a.root/'selection.json').read_text())
    ids=set(selection['episodes']); columns=['episode_index','frame_index','task_index','observation.state','action','observation.images.image','observation.images.image2']
    states=[]; actions=[]; front=[]; wrist=[]; episode_ids=[]; frame_ids=[]
    for path in selection['files']:
        table=pq.read_table(a.root/path,columns=columns)
        table=table.filter(__import__('pyarrow').compute.is_in(table['episode_index'],value_set=__import__('pyarrow').array(sorted(ids))))
        assert all(int(x)==selection['task_index'] for x in table['task_index'].to_pylist())
        for row in table.to_pylist():
            states.append(row['observation.state']); actions.append(row['action']); episode_ids.append(row['episode_index']); frame_ids.append(row['frame_index'])
            for key,out in [('observation.images.image',front),('observation.images.image2',wrist)]:
                val=row[key]; im=Image.open(io.BytesIO(val['bytes'])).convert('RGB'); out.append(np.array(im.resize((a.size,a.size),Image.Resampling.BILINEAR)))
        print(f'Loaded {path}: {len(states)} selected frames',flush=True)
    order=np.lexsort((frame_ids,episode_ids))
    arrays=dict(state=np.asarray(states,dtype=np.float32)[order],action=np.asarray(actions,dtype=np.float32)[order],front=np.asarray(front,dtype=np.uint8)[order],wrist=np.asarray(wrist,dtype=np.uint8)[order],episode=np.asarray(episode_ids,dtype=np.int64)[order])
    assert set(arrays['episode'])==ids,'Missing or unexpected demonstration episodes'
    aa=arrays['state'][:,3:6];angles=np.linalg.norm(aa,axis=1);flip=(aa[:,0]<0)&(angles>1e-8);aa[flip]*=((angles[flip]-2*np.pi)/angles[flip])[:,None]
    assert len(set(arrays['episode']))<=50
    np.savez(a.root/'soup_128.npz',**arrays)
    Image.fromarray(np.concatenate([arrays['front'][0],arrays['wrist'][0]],axis=1)).resize((768,384)).save(a.root/'training_sample.png')
    report=dict(selection,frames=len(states),image_size=a.size,state_min=arrays['state'].min(0).tolist(),state_max=arrays['state'].max(0).tolist(),action_min=arrays['action'].min(0).tolist(),action_max=arrays['action'].max(0).tolist())
    (a.root/'prepared.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
