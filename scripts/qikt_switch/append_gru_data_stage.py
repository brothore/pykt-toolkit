"""Append one prepared direction once; preserve running jobs and queue slots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--family',choices=['WP','GS'],required=True);a=p.parse_args();root=a.root.resolve();repo=Path(__file__).resolve().parents[2]
    kind={'WP':'progressive','GS':'simulation'}[a.family];record=root/(kind+'_queue.json');archive=Path('/data/pykt-toolkit-archive/gru_data_v1_20261115')
    with (root/'.append_stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():print(record.read_text());return
        # Submit only code that has actually passed its acceptance checks.
        if a.family=='GS' and not (root/'simulator_acceptance.json').exists():raise ValueError('Simulator acceptance missing')
        names=['WP_static_control']+[f'WP_r{i}' for i in [1,2,3]] if a.family=='WP' else [f'GS_control_m{x}' for x in [5,10,20]]+[f'GS_r{i}' for i in [1,2,3]]
        for name in names:
            target=archive/'runs'/name;link=root/'runs'/name
            if link.exists() and not link.is_symlink():raise ValueError('Existing unmanaged output: '+str(link))
            target.mkdir(parents=True,exist_ok=True)
            if not link.exists():link.symlink_to(target,target_is_directory=True)
        cpu_env={**os.environ,'TS_SOCKET':'/tmp/pykt-qikt-cpu-20261104.sock'};gpu_env={**os.environ,'TS_SOCKET':'/tmp/pykt-gru-data-v1-20261115.sock'}
        def submit(command,env,label):
            listing=subprocess.check_output(['tsp'],env=env,text=True)
            # Recovery guard: if a crash occurred between submission and the
            # record write, recover the unique label rather than repeat work.
            matches=[int(line.split()[0]) for line in listing.splitlines() if '['+label+']' in line]
            if len(matches)>1:raise ValueError('Duplicate existing stage labels')
            return matches[0] if matches else int(subprocess.check_output(command,env=env,text=True).strip())
        common=['env','PYTHONPATH='+str(repo),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2',sys.executable]
        clabel='GRU-data-prepare-'+kind;glabel='GRU-data-'+a.family
        cpu_cmd=['tsp','-L',clabel]+common[:1]+['CUDA_VISIBLE_DEVICES=']+common[1:]+[str(repo/'scripts/qikt_switch/prepare_gru_followup_views.py'),'--root',str(root),'--kind',kind]
        cpu=submit(cpu_cmd,cpu_env,clabel)
        # This launcher itself may run with CUDA hidden for CPU safety. GPU
        # children must explicitly override that inherited preparation setting.
        gpu_cmd=['tsp','-D','1','-L',glabel]+common[:1]+['CUDA_VISIBLE_DEVICES=0','CUDA_LAUNCH_BLOCKING=1']+common[1:]+[str(repo/'scripts/qikt_switch/run_gru_view_family.py'),'--root',str(root),'--family',a.family]
        gpu=submit(gpu_cmd,gpu_env,glabel)
        sources=[Path(__file__),repo/'scripts/qikt_switch/prepare_gru_followup_views.py',repo/'scripts/qikt_switch/train_gru_views.py',repo/'scripts/qikt_switch/run_gru_view_family.py']
        if a.family=='GS':sources.append(repo/'scripts/qikt_switch/gru_student_simulator.py')
        snapshot=root/'source_snapshots'/f'{kind}_{int(time.time())}';snapshot.mkdir(parents=True,exist_ok=True)
        for source in sources:shutil.copy2(source,snapshot/source.name)
        info=dict(family=a.family,kind=kind,preparation_cpu_job=cpu,id=gpu,submitted=time.time(),cpu_command=cpu_cmd,command=gpu_cmd,maximum_trainings=len(names),reserved_outputs=names,
            sources={str(p):digest(p) for p in sources},snapshot=str(snapshot),resource_policy='Existing measured one-GPU slot unchanged; CPU preparation parallel; no live experiment stopped')
        atomic_json(record,info);print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':main()
