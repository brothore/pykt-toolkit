"""CPU result ledger; GPU resource sampling is a separate independent task."""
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
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());started=time.time();last=None;repo=Path(__file__).resolve().parents[2];last_terminal=False
    while time.time()-started<172800:
        states=[]
        for name in plan['families']:
            path=root/'families'/name/'state.json';states.append(json.loads(path.read_text()) if path.exists() else dict(family=name,status='queued',rounds=[]))
        completed=list((root/'runs').glob('*/training_complete.json'));balances=sorted((root/'runs').glob('*/balance.json'));signature=[(str(path),digest(path)) for path in balances if time.time()-path.stat().st_mtime>10];terminal=all(s['status'] in ['completed','skipped','failed','stopped'] for s in states)
        atomic_json(root/'ledger.json',dict(updated=time.time(),trained=len(completed),evaluated=len(balances),maximum_trainings=6,states=states,terminal=terminal))
        lines=['# V2.3执行进度','',datetime.now().astimezone().isoformat(timespec='seconds'),'',f'新训练完成{len(completed)}项，标准开发窗口评估{len(balances)}项；最多6项。第一阶段E/M/D成功且无候选才运行K1/K2/K3。','', '|任务|状态|阶段|','|---|---|---|']
        for s in states:lines.append(f"|{s['family']}|{s['status']}|{s.get('stage',s.get('reason',''))}|")
        latest=root/'latest_resources.json'
        if latest.exists():
            r=json.loads(latest.read_text());lines.extend(['',f"独立采样：GPU忙碌率/显存MiB/功耗W=`{r['gpu_csv']}`；真实CUDA进程=`{r['physical_gpu_processes_csv'].replace(chr(10), '; ')}`。"])
        lines+=['','[上一批完成复盘](22_V22完成复盘与接续缺口.md) · [本批方案](23_V23方案_排序课程与序列校准保护.md) · [完整结果](24_V23结果汇总.md)']
        target=repo/'docs/QIKT_GRU_弱20训练数据研究/25_V23执行进度.md';temp=target.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(target)
        if signature!=last or terminal!=last_terminal:
            with (root/'report.log').open('a') as log:
                result=subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_temporal.py')),'--root',str(root)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=log)
            if result.returncode:atomic_json(root/'report_failed.json',dict(time=time.time(),exit_code=result.returncode,signature=signature))
            last=signature;last_terminal=terminal
        if terminal:
            atomic_json(root/'finalization.json',dict(status='finished_with_failures' if any(s['status'] in ('failed','stopped') for s in states) else 'bounded_batch_finished',time=time.time(),research_complete=False,next_action='Review completed results and preregister next scientifically justified batch; no infinite auto-retry.'));return
        time.sleep(15)
    atomic_json(root/'observer_timeout.json',dict(time=time.time()))


if __name__=='__main__':main()
