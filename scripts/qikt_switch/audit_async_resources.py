"""Fixed-work execution audit; disposable weights, resumable completed cells."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from container_memory_budget import container_budget
from prediction_progress import atomic_json, digest


def gpu_pids():
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return {int(line.strip()) for line in lines.splitlines() if line.strip().isdigit()}


def snapshot():
    values=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
    busy,used,free=map(int,values.strip().split(','))
    return dict(clock=time.perf_counter(),gpu_utilization=busy,used_mib=used,free_mib=free,**container_budget())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint-dir',required=True);p.add_argument('--batches',type=int,default=96);a=p.parse_args()
    if a.batches<6 or a.batches%6 or a.batches>186:raise ValueError('Batches must divide by6 and be <=186')
    out=a.root.resolve();out.mkdir(parents=True,exist_ok=True);scripts=Path(__file__).resolve().parent
    worker=scripts/'audit_async_worker.py'
    identity=dict(checkpoint_dir=str(Path(a.checkpoint_dir).resolve()),global_batches=a.batches,batch_size=32,threads=2,warmup=4,
                  source_sha256={str(x):digest(x) for x in [Path(__file__),worker,scripts.parents[1]/'pykt/utils/utils.py']})
    marker=out/'identity.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('Audit identity changed')
    atomic_json(marker,identity);children=[];stopping=False;results=[]
    def stop(*_):
        nonlocal stopping
        stopping=True
        for child in children:
            if child.poll() is None:child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def cell(blocking,count):
        nonlocal children
        folder=out/f'blocking{blocking}_c{count}';folder.mkdir(exist_ok=True);result=folder/'result.json'
        if result.exists():return json.loads(result.read_text())
        if stopping:raise SystemExit(130)
        if gpu_pids():raise RuntimeError('Another CUDA process is active; audit deferred without stopping it')
        budget=snapshot()
        if budget['conservative_available_gib']<2*count+6 or budget['free_mib']<count*1200+6144:
            skipped=dict(status='skipped',blocking=blocking,concurrency=count,reason='Admission budget',observation=budget);atomic_json(folder/'skipped.json',skipped);return skipped
        release=folder/'release.json';release.unlink(missing_ok=True);children=[];handles=[];samples=[];started=time.perf_counter();released=None
        try:
            for i in range(count):
                directory=folder/f'worker{i}';directory.mkdir(exist_ok=True)
                for name in ['ready.json','result.json']:(directory/name).unlink(missing_ok=True)
                spec=dict(checkpoint_dir=a.checkpoint_dir,global_batches=a.batches,batch_size=32,threads=2,warmup=4,
                          worker=i,batches=list(range(i,a.batches,count)),release=str(release),cell=folder.name,
                          blocking=blocking,concurrency=count,runtime_flags={'CUDA_LAUNCH_BLOCKING':str(blocking),'CUBLAS_WORKSPACE_CONFIG':':16:8'})
                atomic_json(directory/'spec.json',spec);handle=(directory/'execution.log').open('a');handles.append(handle)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_LAUNCH_BLOCKING=str(blocking),CUBLAS_WORKSPACE_CONFIG=':16:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                command=[sys.executable,str(worker),'--spec',str(directory/'spec.json')]
                children.append(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT))
            atomic_json(folder/'processes.json',dict(pids=[c.pid for c in children],started=time.time(),specs=[str(folder/f'worker{i}/spec.json') for i in range(count)]))
            with (folder/'resources.jsonl').open('a',buffering=1) as log:
                while True:
                    observation=snapshot();samples.append(observation);log.write(json.dumps(observation)+'\n')
                    foreign=gpu_pids()-{c.pid for c in children}
                    if foreign:raise RuntimeError(f'Unregistered CUDA processes entered audit: {sorted(foreign)}')
                    if stopping:raise SystemExit(130)
                    if released is None and all((folder/f'worker{i}/ready.json').exists() for i in range(count)):
                        released=time.perf_counter();atomic_json(release,dict(clock=released))
                    if any(c.poll() not in (None,0) for c in children):raise RuntimeError('Audit worker failed; inspect execution.log')
                    if all(c.poll() is not None for c in children):break
                    if time.perf_counter()-started>180:raise RuntimeError('Cell exceeded180s budget')
                    time.sleep(.25)
            workers=[json.loads((folder/f'worker{i}/result.json').read_text()) for i in range(count)]
            if any(w['status']!='completed' or not w['all_losses_finite'] or not w['flags_match_requested'] for w in workers):raise ValueError('Invalid audit cell')
            if sum(w['steps'] for w in workers)!=a.batches:raise ValueError('Effective work differs')
            end=max(w['timed_end'] for w in workers);seconds=end-released;steady=[s for s in samples if released<=s['clock']<=end]
            value=dict(status='completed',blocking=blocking,concurrency=count,steps=a.batches,steady_seconds=seconds,
                       steps_per_second=a.batches/seconds,scored_positions=sum(w['scored_positions'] for w in workers),
                       scored_positions_per_second=sum(w['scored_positions'] for w in workers)/seconds,
                       end_to_end_seconds=time.perf_counter()-started,gpu_utilization_mean=statistics.mean(s['gpu_utilization'] for s in steady) if steady else None,
                       sampled_peak_mib=max(s['used_mib'] for s in samples),minimum_container_headroom_gib=min(s['container_headroom_gib'] for s in samples),
                       minimum_conservative_available_gib=min(s['conservative_available_gib'] for s in samples),workers=workers)
            atomic_json(result,value);return value
        except BaseException as error:
            atomic_json(folder/'interrupted.json',dict(status='stopped' if stopping else 'failed',error=repr(error),time=time.time()));raise
        finally:
            for child in children:
                if child.poll() is None:child.send_signal(signal.SIGTERM)
            for child in children:
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            for handle in handles:handle.close()
            children=[]
    with (out/'.audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for blocking,count in [(1,1),(0,1),(0,2),(0,3)]:
            result=cell(blocking,count);results.append(result);atomic_json(out/'progress.json',dict(results=results))
        sync,async_single=results[:2];parity=None
        if sync['status']==async_single['status']=='completed':
            x,y=sync['workers'][0],async_single['workers'][0]
            parity=dict(initial_weights_equal=x['initial_state_sha256']==y['initial_state_sha256'],final_weights_equal=x['final_state_sha256']==y['final_state_sha256'],same_steps=x['steps']==y['steps'],same_positions=x['scored_positions']==y['scored_positions'])
        atomic_json(out/'summary.json',dict(status='completed',identity=identity,measurements=results,synchronous_asynchronous_parity=parity,limitations=['One short repeat, native baseline workload; combination workload needs live observation.','Training batch32 fixed; startup/digest costs excluded from steady seconds and included end-to-end.']))
        if not parity or not all(parity.values()):raise RuntimeError('Blocking/async parity failed; do not start scientific batch')


if __name__=='__main__':main()
