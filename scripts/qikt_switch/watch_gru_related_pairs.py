"""CPU-only durable observation of real GPU processes and bounded trials."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest
from container_memory_budget import container_budget


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());started=time.time();last=None;repo=Path(__file__).resolve().parents[2];last_report=0
    with (root/'resource_samples.jsonl').open('a',buffering=1) as resource_log:
        while time.time()-started<172800:
            states=[]
            for family in plan['families']:
                path=root/'families'/family/'state.json';states.append(json.loads(path.read_text()) if path.exists() else dict(family=family,status='queued',rounds=[]))
            completed=list((root/'runs').glob('*/training_complete.json'));balances=sorted((root/'runs').glob('*/balance.json'));signature=[(str(path),digest(path)) for path in balances if time.time()-path.stat().st_mtime>10];terminal=all(s['status'] in ['completed','failed','stopped'] for s in states)
            identities={}
            for path in (root/'runs').glob('*/identity.json'):
                identity=json.loads(path.read_text());pid=identity['pid'];progress=path.parent/'training_progress.json';identities[str(pid)]=dict(run=path.parent.name,phase='training' if not (path.parent/'training_complete.json').exists() else 'training_complete',progress=json.loads(progress.read_text()) if progress.exists() else None)
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip()
            processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip()
            observation=dict(time=time.time(),gpu_csv=gpu,physical_gpu_processes_csv=processes,registered_training=identities,**container_budget());resource_log.write(json.dumps(observation)+'\n')
            atomic_json(root/'ledger.json',dict(updated=time.time(),trained=len(completed),evaluated=len(balances),maximum_trainings=9,states=states,terminal=terminal,resources=observation))
            lines=['# V2.2执行进度','',datetime.now().astimezone().isoformat(timespec='seconds'),'',f'新训练完成{len(completed)}次，标准开发窗口评估完成{len(balances)}次；最多9次，候选即暂停。','', '|方向|状态|已评估轮次|','|---|---|---:|']
            for s in states:lines.append(f"|{s['family']}|{s['status']}|{len(s.get('rounds',[]))}|")
            lines+=['',f'GPU采样（忙碌率%、显存MiB、功耗W）：`{gpu}`。实际CUDA进程：`{processes}`。','', '同一tsp队列初始2槽，已比较异步1/2/3并发；不把CPU报告进程当作训练实例。','', '[方案](19_V22方案_相关历史与排序组合.md) · [完整结果](20_V22结果汇总.md) · [资源复盘](../GPU调度复盘_20261117.md)']
            target=repo/'docs/QIKT_GRU_弱20训练数据研究/21_V22执行进度.md';temp=target.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(target)
            if (signature!=last and signature) or terminal or last is None:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
                with (root/'report.log').open('a') as log:
                    result=subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_related_pairs.py')),'--root',str(root)],env=env,stdout=log,stderr=log)
                if result.returncode:atomic_json(root/'report_failed.json',dict(time=time.time(),exit_code=result.returncode))
                else:last=signature;last_report=time.time()
            if terminal:
                atomic_json(root/'finalization.json',dict(status='finished_with_failures' if any(s['status']!='completed' for s in states) else 'bounded_batch_finished',time=time.time(),research_complete=False));return
            time.sleep(5)
    atomic_json(root/'observer_timeout.json',dict(time=time.time()))


if __name__=='__main__':main()
