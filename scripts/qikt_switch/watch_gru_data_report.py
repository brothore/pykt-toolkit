"""CPU observer publishes completed predictions; no GPU or training mutation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();start=time.time();last=None
    while time.time()-start<86400:
        candidates=sorted((root/'runs').glob('*/balance.json'))
        stable=[p for p in candidates if time.time()-p.stat().st_mtime>10]
        signature=[(str(p),digest(p)) for p in stable]
        if signature and signature!=last:
            try:
                with (root/'report_launcher.log').open('a') as log:
                    subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_data_v1.py')),'--root',str(root)],stdout=log,stderr=log,check=True)
                last=signature;atomic_json(root/'report_watch.json',dict(status='monitoring',updated=time.time(),published_comparisons=len(stable),failures=0))
            except subprocess.CalledProcessError as e:
                atomic_json(root/'report_watch.json',dict(status='failed_requires_review',updated=time.time(),error=repr(e)));raise
        design=json.loads((root/'design.json').read_text());states=[]
        for family in design['families']:
            path=root/'families'/family/'state.json';states.append(json.loads(path.read_text()).get('status') if path.exists() else 'queued')
        ep=root/'expert_phase/state.json';states.append(json.loads(ep.read_text()).get('status') if ep.exists() else 'queued')
        if all(s in ['completed','failed','stopped'] for s in states):
            atomic_json(root/'report_watch.json',dict(status='first_batch_terminal',updated=time.time(),family_states=states,remaining_catalogue='Window/generative stages tracked separately; not overall research completion'));return
        time.sleep(30)
    atomic_json(root/'report_watch.json',dict(status='bounded_monitor_timeout',updated=time.time()))


if __name__=='__main__':main()
