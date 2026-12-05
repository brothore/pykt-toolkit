"""Generic CPU campaign ledger, separate from continuous resource sampling."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());repo=Path(__file__).resolve().parents[2];started=time.time();previous=None
    while time.time()-started<172800:
        states=[]
        for name in plan['families']:
            path=root/'families'/name/'state.json';states.append(json.loads(path.read_text()) if path.exists() else dict(family=name,status='queued',rounds=[]))
        trained=list((root/'runs').glob('*/training_complete.json'));balanced=sorted((root/'runs').glob('*/balance.json'));terminal=all(s['status'] in ('completed','failed','stopped','skipped') for s in states);signature=[(str(path),digest(path)) for path in balanced if time.time()-path.stat().st_mtime>10]
        atomic_json(root/'ledger.json',dict(updated=time.time(),trained=len(trained),evaluated=len(balanced),maximum_trainings=plan['maximum_trainings'],states=states,terminal=terminal))
        lines=[f"# {plan['title']}：执行进度",'',datetime.now().astimezone().isoformat(timespec='seconds'),'',f"完成训练{len(trained)}项，配对评估{len(balanced)}项，上限{plan['maximum_trainings']}项。",'', '|任务|状态|阶段|','|---|---|---|']
        for state in states:lines.append(f"|{state['family']}|{state['status']}|{state.get('stage',state.get('reason',''))}|")
        latest=root/'latest_resources.json'
        if latest.exists():
            r=json.loads(latest.read_text());lines+=['',f"独立GPU采样（忙碌率%、显存MiB、功耗W）：`{r['gpu_csv']}`；真实CUDA进程：`{r['physical_gpu_processes_csv'].replace(chr(10),'; ')}`。"]
        lines+=['',plan['queue_notes'],'',f"[训练方案]({Path(plan['protocol']).name}) · [完整结果]({plan['report_doc']})"]
        target=repo/plan['progress_doc'];temp=target.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(target)
        current=(signature,terminal)
        if current!=previous:
            with (root/'report.log').open('a') as log:
                result=subprocess.run([sys.executable,str(repo/plan['report_adapter']),'--root',str(root)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=log)
            if result.returncode:atomic_json(root/'report_failed.json',dict(time=time.time(),exit_code=result.returncode,signature=signature))
            previous=current
        if terminal:
            atomic_json(root/'finalization.json',dict(time=time.time(),status='finished_with_failures' if any(s['status'] in ('failed','stopped') for s in states) else 'bounded_batch_finished',research_complete=False));return
        time.sleep(15)
    atomic_json(root/'observer_timeout.json',dict(time=time.time()))


if __name__=='__main__':main()
