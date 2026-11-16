"""CPU tsp gate: all parallel families must finish before final metric audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();started=time.time()
    while time.time()-started<86400:
        states={};live=[]
        for family in ['baseline','mtkt_time','ukt_cov','lef_additive','mtkt_cic']:
            path=a.root/'families'/family/'state.json'
            states[family]=json.loads(path.read_text()) if path.exists() else {'status':'queued'}
            pid=states[family].get('pid')
            if pid:
                proc=Path(f'/proc/{pid}/cmdline')
                try:
                    if 'run_akt_campaign.py' in proc.read_bytes().decode().replace('\0',' '):live.append(pid)
                except FileNotFoundError:pass
        terminal=all(s['status'] in ['completed','failed','stopped'] for s in states.values())
        atomic_json(a.root/'final_gate.json',dict(started=started,updated=time.time(),states={k:s['status'] for k,s in states.items()},live_family_pids=live))
        if terminal and not live:
            subprocess.run([sys.executable,str(Path(__file__).with_name('finalize_akt_campaign.py')),'--root',str(a.root)],check=True);return
        time.sleep(15)
    raise TimeoutError('AKT final gate exceeded 24-hour bounded wait')


if __name__=='__main__':main()
