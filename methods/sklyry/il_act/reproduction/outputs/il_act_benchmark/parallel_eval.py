"""Run unchanged official evaluation in isolated task workers and merge disjoint results."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TASKS=['spatial_t0','object_t0','goal_t0','long_t0']

def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def worker(a,models):
    task=a.worker;info=models['tasks'][task];out=a.out/'shards'/task;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():print('ALREADY_COMPLETE',task,flush=True);return
    port=a.port+TASKS.index(task)
    serverlog=(out/'policy_server.log').open('a')
    cmd=[str(ROOT/'work/venv-act/bin/python'),str(ROOT/'outputs/il_act_benchmark/serve_act.py'),'--checkpoint',info['checkpoint'],'--task',task,'--port',str(port)]
    server=subprocess.Popen(cmd,cwd=ROOT,stdout=serverlog,stderr=subprocess.STDOUT)
    try:
        ready=False
        for _ in range(90):
            if server.poll() is not None:raise RuntimeError(f'Policy server failed; see {out}/policy_server.log')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as r:ready=r.status==200
            except OSError:pass
            if ready:break
            time.sleep(1)
        if not ready:raise TimeoutError('ACT server startup timed out')
        sys.path.insert(0,str(ROOT/'work/libero-rsi-bench'))
        import harness.evaluate as ev
        from harness.env_adapter import EpisodeResult
        previous={}
        partial=out/'episodes.partial.jsonl'
        if partial.exists():previous={x['episode_id']:x for x in map(json.loads,partial.read_text().splitlines())}
        original=ev.rollout_episode
        def recording(*args,**kwargs):
            spec=args[2];key=spec['episode_id']
            if key in previous:
                result=EpisodeResult(**previous[key]);ledger=kwargs['ledger'];ledger.online_episodes+=1;ledger.online_env_steps+=result.steps_taken
                print('RESTORED',task,key,flush=True);return result
            begin=time.monotonic();result=original(*args,**kwargs)
            with partial.open('a') as f:f.write(json.dumps(result.to_dict())+'\n')
            print(json.dumps(dict(task=task,episode=key,success=result.success_1_0x,success_extended=result.success_1_5x,steps=result.steps_taken,seconds=round(time.monotonic()-begin,2))),flush=True)
            return result
        ev.rollout_episode=recording
        ev.run_evaluation(split=a.split,out_dir=out,env_backend='libero',perception_mode='rgbd_projection',policy_url=f'http://127.0.0.1:{port}',confirm_unseal=a.split!='dev',demo_count=info['demo_count'],gpu_hours=info['gpu_hours'],task_filter=[task],limit=a.limit,save_videos=a.videos)
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait()
        serverlog.close()

def merge(a,models):
    runs=[json.loads((a.out/'shards'/task/'summary.json').read_text()) for task in a.tasks]
    episodes=[]
    for task in a.tasks:episodes.extend(map(json.loads,(a.out/'shards'/task/'episodes.jsonl').read_text().splitlines()))
    ids=[e['episode_id'] for e in episodes];assert len(ids)==len(set(ids)),'Duplicate scored episode'
    sys.path.insert(0,str(ROOT/'work/libero-rsi-bench'))
    from protocol.generate_splits import verify_lock
    lock=json.loads((ROOT/'work/libero-rsi-bench/protocol/splits.lock.json').read_text());verify_lock(lock)
    split={'test_id':'sealed_id','test_ood':'sealed_ood'}.get(a.split,a.split)
    expected=[]
    for task in a.tasks:
        selected=[x['episode_id'] for x in lock['splits'][split] if x['task_key']==task];expected.extend(selected[:a.limit] if a.limit else selected)
    assert set(ids)==set(expected),'Result coverage differs from locked protocol'
    assert all(x['sealed_sha256']==lock['sealed_sha256'] for x in runs)
    order={e['episode_id']:i for i,e in enumerate(lock['splits'][split])};episodes.sort(key=lambda e:order[e['episode_id']])
    summary=dict(runs[0]);n=len(episodes);k1=sum(x['success_1_0x'] for x in episodes);k2=sum(x['success_1_5x'] for x in episodes)
    summary.update(num_episodes=n,success_1_0x_count=k1,success_1_5x_count=k2,sr_1_0x=k1/n,sr_1_5x=k2/n,mean_steps=sum(x['steps_taken'] for x in episodes)/n,mean_macro_turns=sum(x['macro_turns'] for x in episodes)/n,per_task={task:r['per_task'][task] for task,r in zip(a.tasks,runs)},per_ood_axis={})
    for ep in episodes:
        if not ep.get('ood_axis'):continue
        b=summary['per_ood_axis'].setdefault(ep['ood_axis'],dict(n=0,sr_1_0x=0,sr_1_5x=0));b['n']+=1;b['sr_1_0x']+=ep['success_1_0x'];b['sr_1_5x']+=ep['success_1_5x']
    for b in summary['per_ood_axis'].values():b.update(sr_1_0x_rate=b['sr_1_0x']/b['n'],sr_1_5x_rate=b['sr_1_5x']/b['n'])
    ledger=dict(runs[0]['cost_ledger'])
    for field in ledger:ledger[field]=sum(r['cost_ledger'][field] for r in runs)
    # Training costs are method-level once; evaluation episodes/steps are summed.
    ledger['demo_count']=sum(models['tasks'][t]['demo_count'] for t in a.tasks);ledger['gpu_hours']=sum(models['tasks'][t]['gpu_hours'] for t in a.tasks)
    summary['cost_ledger']=ledger;summary['model_count']=len(a.tasks);summary['render_backend']=os.environ.get('MUJOCO_GL','unknown');summary['eval_wall_sec_semantics']='Sum of task-worker elapsed seconds; workers run concurrently'
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));(a.out/'episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in episodes));(a.out/'models_used.json').write_text(json.dumps(models,indent=2));print('MERGED',json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test_id','test_ood'],required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tasks',nargs='+',default=TASKS);p.add_argument('--limit',type=int);p.add_argument('--jobs',type=int,default=4);p.add_argument('--port',type=int,default=8810);p.add_argument('--worker',choices=TASKS);p.add_argument('--videos',action='store_true');a=p.parse_args();a.out=a.out.resolve();a.models=a.models.resolve();models=json.loads(a.models.read_text())
    for info in models['tasks'].values():
        if not Path(info['checkpoint']).is_absolute():info['checkpoint']=str((a.models.parent/info['checkpoint']).resolve())
    if a.split!='dev':
        assert models.get('frozen'),'Final evaluation requires a frozen model index'
        assert file_sha(ROOT/'work/libero-rsi-bench/protocol/splits.lock.json')==models['split_lock_sha256'],'Frozen protocol split changed'
        for item in models['tasks'].values():
            for name,digest in item['sha256'].items():assert file_sha(Path(item['checkpoint'])/name)==digest,'Frozen checkpoint changed'
        assert file_sha(ROOT/'outputs/il_act_benchmark/serve_act.py')==models['policy_sha256'],'Frozen policy code changed'
    if a.worker:worker(a,models);return
    a.out.mkdir(parents=True,exist_ok=True)
    signature=dict(models=models,split=a.split,tasks=a.tasks,limit=a.limit,videos=a.videos,render_backend=os.environ.get('MUJOCO_GL','unknown'),policy_sha256=file_sha(ROOT/'outputs/il_act_benchmark/serve_act.py'))
    signature_path=a.out/'run_signature.json'
    if signature_path.exists():assert json.loads(signature_path.read_text())==signature,'Existing results use a different model or evaluation configuration'
    else:signature_path.write_text(json.dumps(signature,indent=2))
    def run(task):
        log=a.out/f'{task}.log'
        cmd=[sys.executable,str(Path(__file__).resolve()),'--split',a.split,'--models',str(a.models),'--out',str(a.out),'--worker',task,'--port',str(a.port)]
        if a.limit:cmd+=['--limit',str(a.limit)]
        if a.videos:cmd+=['--videos']
        with log.open('a') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'{task} failed: {log}')
        return task
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit(run,t) for t in a.tasks]
        for f in concurrent.futures.as_completed(futures):print('COMPLETED',f.result(),flush=True)
    merge(a,models)
if __name__=='__main__':main()
