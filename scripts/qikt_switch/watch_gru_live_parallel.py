"""Bounded observation of real OOF3/OOF4 overlap; never signals training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from container_memory_budget import container_budget
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;out=root/'live_parallel';initial=json.loads((out/'initial.json').read_text());observations=[];start=time.time();decision=None
    while time.time()-start<360:
        budget=container_budget();gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip();rates={};counts={}
        for name,exclude in initial['exclude_through_epoch'].items():
            path=root/'runs'/name/'epoch_metrics.json';rows=json.loads(path.read_text()) if path.exists() else [];durations=[];steps=[]
            for i,row in enumerate(rows):
                if row['epoch']>exclude:
                    durations.append(row['epoch_elapsed_seconds']);steps.append(row['optimizer_steps']-(rows[i-1]['optimizer_steps'] if i else 0))
            counts[name]=len(steps)
            if steps:rates[name]=sum(steps)/sum(durations)
        observations.append(dict(time=time.time(),container=budget,gpu=gpu,counts=counts,batch_per_second=rates));atomic_json(out/'observations.json',observations)
        if budget['conservative_available_gib']<6 or int(gpu.split(',')[-1])<6144:
            decision=dict(slots=1,reason='Safety headroom limit; close future admission without interrupting existing tasks');break
        if len(rates)==2 and all(v>=3 for v in counts.values()):
            combined=sum(rates.values())
            ratio=sum(rates[name]/reference for name,reference in initial['single_rates'].items()) if 'single_rates' in initial else combined/initial['single_batch_per_second']
            decision=dict(slots=2 if ratio>=.95 else 1,combined_batch_per_second=combined,single_batch_per_second=initial['single_batch_per_second'],ratio=ratio,
                reason='Three complete overlap epochs per real arm; combined equivalent-single work uses per-load solo rates, train+validation, same batch32/length200 backbone; not all future phases optimal');break
        time.sleep(10)
    if decision is None:decision=dict(slots=1,reason='Insufficient comparable completed epochs inside six-minute budget')
    subprocess.run(['tsp','-S',str(decision['slots'])],env={**os.environ,'TS_SOCKET':initial['socket']},check=True)
    decision.update(ended=time.time(),interrupted_live_tasks=False);atomic_json(out/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':main()
