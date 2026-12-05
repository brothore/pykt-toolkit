"""CPU-only ledger and incremental report for queued pair-loss directions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());start=time.time();last=None;repo=Path(__file__).resolve().parents[2]
    while time.time()-start<172800:
        states=[]
        for family in plan['families']:
            p=root/'families'/family/'state.json';states.append(json.loads(p.read_text()) if p.exists() else dict(family=family,status='queued',rounds=[]))
        completed=list((root/'runs').glob('*/training_complete.json'));balances=sorted((root/'runs').glob('*/balance.json'));signature=[(str(p),digest(p)) for p in balances if time.time()-p.stat().st_mtime>10];terminal=all(s['status'] in ['completed','failed','stopped'] for s in states)
        atomic_json(root/'ledger.json',dict(updated=time.time(),trained=len(completed),evaluated=len(balances),maximum_trainings=9,states=states,terminal=terminal))
        lines=['# V2.1序列内配对：执行进度','',datetime.now().astimezone().isoformat(timespec='seconds'),'',f'新训练完成{len(completed)}次，评估完成{len(balances)}次，上限9次；A0、B0和既有预测缓存直接复用。','', '| 方向 | 状态 | 完成轮次 |','|---|---|---:|']
        for s in states:lines.append(f"| {s['family']} | {s['status']} | {len(s.get('rounds',[]))} |")
        lines+=['','[先验复盘](15_先验复盘_为何多数改动收益接近.md) · [训练方案](16_V21方案_序列内成对监督.md) · [完整结果](17_V21结果汇总.md)','', '同一tsp GPU队列实测单路连续执行，CPU分析与报告并行；每个方向最多3轮，首次候选记录即暂停，不重复跑旧实验。']
        target=repo/'docs/QIKT_GRU_弱20训练数据研究/18_V21执行进度.md';temp=target.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(target)
        if signature!=last and signature or terminal or last is None:
            try:
                with (root/'report.log').open('a') as log:subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_uid_pairs.py')),'--root',str(root)],stdout=log,stderr=log,check=True)
                last=signature
            except subprocess.CalledProcessError as error:atomic_json(root/'report_failed.json',dict(time=time.time(),error=repr(error)));raise
        if terminal:
            atomic_json(root/'finalization.json',dict(status='finished_with_failures' if any(s['status']!='completed' for s in states) else 'bounded_batch_finished',time=time.time(),research_complete=False));return
        time.sleep(30)
    atomic_json(root/'observer_timeout.json',dict(time=time.time()))


if __name__=='__main__':main()
