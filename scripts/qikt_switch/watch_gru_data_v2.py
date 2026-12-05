"""CPU observer: record phases and publish only newly committed results."""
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
        for name in plan['families']:
            p=root/'families'/name/'state.json';states.append(json.loads(p.read_text()) if p.exists() else dict(family=name,status='queued',rounds=[]))
        trained=list((root/'runs').glob('*/training_complete.json'));balances=sorted((root/'runs').glob('*/balance.json'));signature=[(str(p),digest(p)) for p in balances if time.time()-p.stat().st_mtime>10]
        terminal=all(s['status'] in ['completed','failed','stopped'] for s in states);ledger=dict(updated=time.time(),trained=len(trained),evaluated=len(balances),maximum_trainings=13,states=states,terminal=terminal)
        atomic_json(root/'ledger.json',ledger)
        lines=['# 第二轮执行进度','',datetime.now().astimezone().isoformat(timespec='seconds'),'',f'已完成训练{len(trained)}次、评估{len(balances)}次，上限13次；首次候选后暂停后续轮次。','', '| 方向 | 状态 | 完成轮次 |','|---|---|---:|']
        for s in states:lines.append(f"| {s['family']} | {s['status']} | {len(s.get('rounds',[]))} |")
        lines+=['','[方案与有界轮次](10_V2方案_保留原生监督再补弱.md) · [完整结果](11_V2结果汇总.md)','', '开发窗口windowauclate_mean来自已补齐的原生QIKT题目晚融合出口，正式测试未参与；各配置的完整元信息和检查点保存在本地run目录。']
        target=repo/'docs/QIKT_GRU_弱20训练数据研究/12_V2执行进度.md';tmp=target.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(target)
        if (signature and signature!=last) or terminal:
            try:
                with (root/'report.log').open('a') as log:subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_data_v2.py')),'--root',str(root)],stdout=log,stderr=log,check=True)
                last=signature
            except subprocess.CalledProcessError as error:
                atomic_json(root/'report_failed.json',dict(error=repr(error),time=time.time()));raise
        if terminal:
            atomic_json(root/'finalization.json',dict(status='finished_with_failures' if any(s['status']!='completed' for s in states) else 'bounded_batch_finished',ended=time.time(),research_complete=False));return
        time.sleep(30)
    atomic_json(root/'observer_timeout.json',dict(time=time.time()))


if __name__=='__main__':main()
