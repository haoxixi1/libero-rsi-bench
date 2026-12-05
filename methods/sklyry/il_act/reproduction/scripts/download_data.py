"""Download exactly the original selected demonstrations; no training or evaluation."""
import argparse
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
TASKS=('spatial_t0','object_t0','goal_t0','long_t0')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,required=True)
    args=parser.parse_args()
    from huggingface_hub import hf_hub_download
    source=ROOT/'outputs/il_act_benchmark/datasets_selection'/f'{args.task}.json'
    selection=json.loads(source.read_text(encoding='utf-8'))
    if len(selection['episodes'])>50 or len(set(selection['episodes']))!=len(selection['episodes']):
        raise ValueError('Invalid demonstration selection')
    folder=ROOT/'work/datasets'/args.task
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/'selection.json'
    if target.exists() and json.loads(target.read_text())!=selection:
        raise RuntimeError('Existing selection differs; refusing overwrite')
    target.write_text(json.dumps(selection,indent=2)+'\n',encoding='utf-8')
    for name in selection['files']:
        path=(folder/name).resolve()
        path.relative_to(folder.resolve())
        if path.exists():
            continue
        cached=hf_hub_download(repo_id=selection['repo_id'],repo_type='dataset',
                               revision=selection['revision'],filename=name)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(cached,path)
    print(f'{args.task}: {len(selection["episodes"])} selected demonstrations staged at {folder}')

if __name__=='__main__':main()
