"""One preregistered recipe, with explicit successful prerequisite gating."""
import argparse
import fcntl
import json
import signal
from pathlib import Path
import time
from prediction_progress import atomic_json,digest
from gru_exposure_trial import execute_exposure_trial


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--recipe',required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());recipe=plan['families'][a.recipe];folder=root/'families'/a.recipe;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=folder/'state.json'
        if marker.exists() and json.loads(marker.read_text())['status'] in ['completed','skipped']:
            return
        state=dict(status='running',stage='prerequisite_check',family=a.recipe,started=time.time(),rounds=[]);atomic_json(marker,state)
        def request_stop(*_):
            raise SystemExit(130)
        previous_handlers={sig:signal.signal(sig,request_stop) for sig in (signal.SIGTERM,signal.SIGINT)}
        try:
            if recipe.get('requires_no_candidate'):
                state.update(status='waiting',stage='prerequisite_check');atomic_json(marker,state);deadline=time.time()+14400
                while True:
                    ready=[];failed=[]
                    for name in recipe['requires_no_candidate']:
                        path=root/'families'/name/'state.json'
                        if not path.exists():continue
                        prerequisite_state=json.loads(path.read_text())
                        if prerequisite_state['status'] in ['failed','stopped','skipped']:failed.append(name)
                        if prerequisite_state['status']=='completed':ready.append(name)
                    if failed:
                        state.update(status='skipped',ended=time.time(),reason=f'Prerequisite not successfully complete: {failed}');atomic_json(marker,state);return
                    if len(ready)==len(recipe['requires_no_candidate']):break
                    if time.time()>deadline:raise RuntimeError('Prerequisite wait exceeded4h; no training was started')
                    time.sleep(3)
                inputs={};candidates=[]
                for name in ready:
                    path=root/'runs'/name/'balance.json';b=json.loads(path.read_text());inputs[str(path)]=digest(path)
                    if b['weak20_candidate']:candidates.append(name)
                atomic_json(folder/'prerequisites.json',dict(successful=ready,inputs=inputs,candidates=candidates))
                if candidates:
                    state.update(status='skipped',ended=time.time(),reason='Exploratory candidate found; later mechanism deferred',candidates=candidates);atomic_json(marker,state);return
            state.update(status='running',stage='training_evaluation');atomic_json(marker,state)
            result=execute_exposure_trial(root,plan,a.recipe,recipe,[plan['anchor_control']]+[plan['controls'][name] for name in recipe['controls']])
            state['rounds'].append(dict(round=1,run=result['run'],candidate=result['weak20_candidate']))
            state.update(status='completed',stage='finished',ended=time.time());atomic_json(marker,state)
        except BaseException as error:
            state.update(status='stopped' if isinstance(error,SystemExit) and error.code==130 else 'failed',error=repr(error),ended=time.time());atomic_json(marker,state);raise
        finally:
            for sig,handler in previous_handlers.items():signal.signal(sig,handler)


if __name__=='__main__':main()
