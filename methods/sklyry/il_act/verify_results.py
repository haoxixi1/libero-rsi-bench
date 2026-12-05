"""Audit the original ACT results and publication files using only Python stdlib."""
from pathlib import Path
import hashlib
import json
from collections import Counter

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'reproduction/outputs/il_act_benchmark'

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def require(value,message):
    if not value:raise RuntimeError(message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    checksums=read(ROOT/'SHA256SUMS.json')
    for name,expected in checksums.items():
        path=(ROOT/name).resolve()
        path.relative_to(ROOT)
        require(path.is_file() and sha(path)==expected,f'Publication file differs: {name}')
        require(path.stat().st_size<100*1024**2,f'Large Git file: {name}')
    frozen=read(BASE/'frozen_models.json')
    require(sha(BASE/'serve_act.py')==frozen['policy_sha256'],'Frozen ACT serving source differs')
    lock=read(BASE/'provenance/protocol/splits.lock.json')
    require(sha(BASE/'provenance/protocol/splits.lock.json')==frozen['split_lock_sha256'],'Split file differs')
    tasks=read(BASE/'provenance/protocol/tasks_manifest.json')['tasks']
    total_demos=0
    for task,info in frozen['tasks'].items():
        for name in ('config.json','training_progress.json'):
            require(sha(BASE/'checkpoints'/task/name)==info['sha256'][name],f'Checkpoint metadata differs: {task}/{name}')
        selection=read(BASE/'datasets_selection'/f'{task}.json')
        require(len(selection['episodes'])==info['demo_count']<=50,f'Demonstration count differs: {task}')
        require(selection['revision']=='affa19c0de0f6bce2a7edd26dddef8a532e7e6f6','Data revision differs')
        total_demos+=info['demo_count']
    require(total_demos==165,'Expert data total differs')
    for split,official,n,counts in [('dev','dev',100,(89,90)),('id','sealed_id',100,(88,91)),('ood','sealed_ood',112,(72,74))]:
        folder=ROOT/'runs'/f'il_act_{split}'
        summary=read(folder/'summary.json')
        rows=[json.loads(x) for x in (folder/'episodes.jsonl').read_text().splitlines() if x.strip()]
        ids=[r['episode_id'] for r in rows]
        require(len(rows)==n and len(set(ids))==n,'Missing/duplicate episodes: '+split)
        require(set(ids)=={r['episode_id'] for r in lock['splits'][official]},'Locked episode coverage differs: '+split)
        require(summary['sealed_sha256']==lock['sealed_sha256'],'Sealed split hash differs')
        for row in rows:
            cfg=tasks[row['task_key']]
            t=row['sustained_success_step']
            require(row['split']==official,'Wrong episode split')
            require(0<row['steps_taken']<=cfg['extended_steps'],'Invalid physical step count')
            for field,cap in [('success_1_0x','standard_steps'),('success_1_5x','extended_steps')]:
                require(row[field]==(t is not None and t<=cfg[cap]),'Success criterion differs')
        actual=tuple(sum(r[k] for r in rows) for k in ('success_1_0x','success_1_5x'))
        require(actual==counts,'Original score differs: '+split)
        require(summary['num_episodes']==n,'Summary episode count differs')
        for value,key,rate in zip(actual,('success_1_0x_count','success_1_5x_count'),('sr_1_0x','sr_1_5x')):
            require(summary[key]==value and summary[rate]==value/n,'Summary score differs')
        require(summary['cost_ledger']['demo_count']==165,'Cost ledger differs')
        require(sum(r['steps_taken'] for r in rows)==summary['cost_ledger']['online_env_steps'],'Step ledger differs')
        for task,metrics in summary['per_task'].items():
            subset=[r for r in rows if r['task_key']==task]
            require(metrics['n']==len(subset),'Per-task denominator differs')
            require(metrics['sr_1_0x']==sum(r['success_1_0x'] for r in subset),'Per-task score differs')
        if split=='ood':
            require(set(Counter(r['ood_axis'] for r in rows).values())=={28},'OOD group size differs')
            for axis,metrics in summary['per_ood_axis'].items():
                subset=[r for r in rows if r['ood_axis']==axis]
                require(metrics['n']==len(subset)==28,'OOD axis denominator differs')
                require(metrics['sr_1_0x']==sum(r['success_1_0x'] for r in subset),'OOD axis score differs')
        print(f'{split.upper()}: {n} unique scored episodes; standard={actual[0]}/{n}, extended={actual[1]}/{n} PASS')
    require(not any(p.suffix in ('.pt','.pth','.safetensors','.npz','.parquet') for p in ROOT.rglob('*') if p.is_file() and 'work' not in p.relative_to(ROOT).parts),'Unexpected weights or datasets in source package')
    print(f'PASS: {len(checksums)} publication file hashes, 165 demonstrations, 312 unique-within-split episodes. Weights are external backups.')

if __name__=='__main__':main()
