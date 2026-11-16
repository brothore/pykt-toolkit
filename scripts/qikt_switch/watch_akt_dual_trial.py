"""Observe an authorized dual-training trial without stopping either training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from container_memory_budget import container_budget
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    record=root/'dual_trial';record.mkdir(exist_ok=True)
    initial=json.loads((record/'initial.json').read_text());started=time.time();observations=[]
    env={**os.environ,'TS_SOCKET':initial['socket']}
    decision=None
    while time.time()-started<360:
        budget=container_budget()
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
        memory_free=int(gpu.split(',')[-1]);rates={};counts={}
        for family,minimum in initial['exclude_through_epoch'].items():
            path=root/'runs'/f'{family}_r1'/'epoch_metrics.json'
            rows=json.loads(path.read_text()) if path.exists() else []
            rows=[r for r in rows if r['epoch']>minimum]
            counts[family]=len(rows)
            if rows:rates[family]=sum(r['training_positions'] for r in rows)/sum(r['total_seconds'] for r in rows)
        observations.append(dict(time=time.time(),container=budget,gpu=gpu,complete_epochs=counts,rates=rates))
        atomic_json(record/'observations.json',observations)
        if budget['conservative_available_gib']<6 or memory_free<6144:
            decision=dict(slots=1,reason='Safety headroom fell below budget; stop new admission, keep live tasks');break
        if len(rates)==2 and all(n>=3 for n in counts.values()):
            combined=sum(rates.values());reference=initial['single_phase_positions_per_second'];ratio=combined/reference
            decision=dict(slots=2 if ratio>=.95 else 1,reason='Three complete epochs per arm; training plus validation wall time',
                combined_positions_per_second=combined,single_reference=reference,ratio=ratio,
                limitation='Different model workloads and epochs; representative phase observation, not a universal optimum or inference calibration.');break
        time.sleep(10)
    if decision is None:decision=dict(slots=1,reason='Comparable completed-phase evidence insufficient within six-minute bound')
    subprocess.run(['tsp','-S',str(decision['slots'])],env=env,check=True)
    decision.update(ended=time.time(),live_tasks_interrupted=False)
    atomic_json(record/'decision.json',decision)
    path=Path('logs/resource_schedule/akt_mechanism_20261115.json')
    resource=json.loads(path.read_text());resource.update(max_active_gpu_trainings=decision['slots'],
        dual_trial_decision=str(record/'decision.json'),updated=time.time(),reason=decision['reason'])
    atomic_json(path,resource)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':main()
