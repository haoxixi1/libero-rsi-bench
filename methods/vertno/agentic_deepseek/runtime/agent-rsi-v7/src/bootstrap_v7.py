"""Load the pinned V6.2 stack, with only the V7 overlay and a separate grasp cache."""
from pathlib import Path
import json
import sys

BASE = Path('/root/autodl-tmp/work/codex/Course-Teacher')
V7 = BASE/'agent-rsi-v7'
V6 = BASE/'agent-rsi-v6-2'
TAG = 'b6faf0a1ee8eb7ea17fb05058c6a18422e76796b09fcf7b6a611a312ffdfdb9f'
HERE = Path(__file__).resolve().parent

def setup():
    sys.path.insert(0,str(V6/'releases'/TAG[:12]))
    import release_v6
    release,common=release_v6.initialize(V6,TAG)
    sys.path.insert(0,str(HERE))
    import runtime_v5,placement_receipt
    runtime_v5.install()
    placement_receipt.install()
    import runtime_v7
    runtime_v7.install()
    return release,common

def runtime(release):
    result=json.loads((release/'runtime.json').read_bytes())
    result['grasp']['port']=5567
    return result

def start_cache():
    import os,subprocess,socket,time
    port=5567
    target=V7/'cache/grasp-pairs.sqlite'
    target.parent.mkdir(parents=True,exist_ok=True)
    log=V7/'logs';log.mkdir(parents=True,exist_ok=True)
    old_cache=str(V6/'formal/grasp-pairs.sqlite').encode()
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try: args=proc.read_bytes().rstrip(b'\0').split(b'\0')
        except OSError: continue
        if b'--cache' in args and os.fsencode(target) in args and str(port).encode() in args:
            return
        if old_cache in args and any(k.endswith(b'/seeded_grasp_server.py') for k in args):
            source=proc.parent; original=args
    if 'source' not in locals(): raise RuntimeError('Prior grasp service was not found')
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',port))==0: raise RuntimeError('Port already in use')
    child_args=list(original);child_args[child_args.index(b'--cache')+1]=os.fsencode(target)
    child_args[child_args.index(b'--port')+1]=str(port).encode()
    environment=dict(pair.split(b'=',1) for pair in (source/'environ').read_bytes().split(b'\0') if b'=' in pair)
    with (log/'grasp.log').open('ab') as stream:
        child=subprocess.Popen(child_args,cwd=(source/'cwd').resolve(),env=environment,stdout=stream,stderr=stream,
                               stdin=subprocess.DEVNULL,start_new_session=True)
    for _ in range(45):
        if child.poll() is not None:raise RuntimeError('V7 cache startup failed; see grasp.log')
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1',port))==0:
                (log/'grasp.pid').write_text(str(child.pid))
                return
        time.sleep(1)
    raise TimeoutError('V7 cache not ready')

if __name__=='__main__':
    start_cache()
