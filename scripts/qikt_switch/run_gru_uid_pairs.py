"""Bounded same-UID pair directions, preserving existing candidates/runs."""
import argparse
import json
from pathlib import Path
import time
from prediction_progress import atomic_json
from gru_pair_trial import execute_pair_trial


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--family',choices=['U','F','H'],required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());definition=plan['families'][a.family];folder=root/'families'/a.family;folder.mkdir(parents=True,exist_ok=True);state=dict(status='running',family=a.family,started=time.time(),rounds=[]);atomic_json(folder/'state.json',state)
    try:
        controls=[plan['anchor_control']]
        if a.family=='H':
            random_control=root/'runs/U_r1'
            if not (random_control/'balance.json').exists():raise ValueError('Random-pair control not successfully complete')
            controls.append(str(random_control))
        for index,(strength,keep) in enumerate(zip(definition['strengths'],definition['keeps']),1):
            result=execute_pair_trial(root,plan,f'{a.family}_r{index}',definition['mode'],strength,keep,controls)
            state['rounds'].append(dict(round=index,run=result['run'],candidate=result['weak20_candidate']));atomic_json(folder/'state.json',state)
            if result['weak20_candidate']:
                state['stop_reason']='First exploratory candidate recorded; remaining rounds paused';break
        state.update(status='completed',ended=time.time());atomic_json(folder/'state.json',state)
    except BaseException as error:
        state.update(status='stopped' if isinstance(error,SystemExit) and error.code==130 else 'failed',error=repr(error),ended=time.time());atomic_json(folder/'state.json',state);raise


if __name__=='__main__':main()
