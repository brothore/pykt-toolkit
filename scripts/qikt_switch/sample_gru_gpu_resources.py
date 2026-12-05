"""Resource sampling independent of slow CPU report generation."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time
from container_memory_budget import container_budget
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());started=time.time();stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    with (root/'continuous_resources.jsonl').open('a',buffering=1) as log:
        while not stop and time.time()-started<172800:
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip()
            physical=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip();pids={line.split(',')[0].strip() for line in physical.splitlines() if line.strip()};registered=[]
            for path in (root/'runs').glob('*/identity.json'):
                identity=json.loads(path.read_text());pid=str(identity['pid'])
                if pid not in pids:continue
                progress=path.parent/'training_progress.json';registered.append(dict(pid=int(pid),run=path.parent.name,phase='training' if not (path.parent/'training_complete.json').exists() else 'training_complete',progress=json.loads(progress.read_text()) if progress.exists() else None))
            sample=dict(time=time.time(),gpu_csv=gpu,physical_gpu_processes_csv=physical,registered_training=registered,**container_budget());log.write(json.dumps(sample)+'\n');atomic_json(root/'latest_resources.json',sample)
            terminal=True
            for name in plan['families']:
                state=root/'families'/name/'state.json'
                if not state.exists() or json.loads(state.read_text())['status'] not in ('completed','failed','stopped','skipped'):terminal=False
            if terminal:
                atomic_json(root/'resource_sampling_complete.json',dict(time=time.time(),status='completed'));return
            time.sleep(5)
    atomic_json(root/'resource_sampling_end.json',dict(time=time.time(),status='stopped' if stop else 'timeout'))


if __name__=='__main__':main()
