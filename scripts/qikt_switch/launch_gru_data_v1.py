"""Concrete launch entry: bounded calibration then prioritized tsp jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--validate',action='store_true');p.add_argument('--append-expert',action='store_true');a=p.parse_args()
    repo=Path(__file__).resolve().parents[2];root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.append_expert:
        target=root/'expert_queue.json'
        if target.exists():raise ValueError('Expert phase already queued')
        env={**os.environ,'TS_SOCKET':'/tmp/pykt-gru-data-v1-20261115.sock'};queue=json.loads((root/'queue.json').read_text())
        oof=[j for j in queue['jobs'] if j.get('family','').startswith('OOF')];dependency=oof[-1]['id']
        cmd=['tsp','-D',str(dependency),'-L','OOF-weak-expert-distill','env','PYTHONPATH='+str(repo),'CUDA_LAUNCH_BLOCKING=1','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2',sys.executable,str(repo/'scripts/qikt_switch/run_gru_expert_phase.py'),'--root',str(root)]
        jid=int(subprocess.check_output(cmd,env=env,text=True).strip());subprocess.run(['tsp','-u',str(jid)],env=env,check=True)
        atomic_json(target,dict(id=jid,command=cmd,dependency=dependency,all_oof_ids=[j['id'] for j in oof],max_extra_trainings=7,submitted=time.time(),
            sources={str(p):digest(p) for p in [Path(__file__),repo/'scripts/qikt_switch/run_gru_expert_phase.py',repo/'scripts/qikt_switch/train_gru_specialist.py']}))
        print('Expert/distillation conditional job',jid);return
    b=repo/'logs/qikt_gru_ukt_20261114/B0/round1/baseline';checkpoint=json.loads((b/'round_summary.json').read_text())['checkpoint_dir']
    families={'D0_native':dict(recipe='native',strengths=[0],control=True)}
    for outer in [1,2,3,4]:
        rest=[x for x in [1,2,3,4] if x!=outer];families[f'OOF{outer}']=dict(recipe='native',strengths=[0],oof=True,split=dict(oof=True,training_folds=rest[:2],selection_fold=rest[2],evaluation_fold=outer))
    families['S0_uniform']=dict(recipe='uniform',strengths=[0],control=True)
    for name,recipe in [('S1_low_state','low_state'),('S2_turn','turn'),('C1_curriculum','curriculum'),('N5_rare','rare'),('N4_uid_balance','uid_balance')]:families[name]=dict(recipe=recipe,strengths=[.5,.25,1.])
    design=dict(version='gru_data_v1',baseline_checkpoint=checkpoint,baseline_predictions=str(b/'validation_window/window_predictions.tsv'),families=families,
        baseline_predictions_sha256=digest(b/'validation_window/window_predictions.tsv'),protocol_sha256=digest(repo/'docs/QIKT_GRU_弱20训练数据研究/00_方案全集与执行协议.md'),
        pending_conditional=['OOF-based specialist and real-data distillation','boundary/multiscale/related history views','progressive switching','train-fitted simulation and local-LLM availability audit'])
    dp=root/'design.json'
    if dp.exists() and json.loads(dp.read_text())!=design:raise ValueError('Prepared campaign changed')
    atomic_json(dp,design)
    protocol=dict(workloads=['training','inference'],concurrencies=[1,2],repeats=[1,2],mixed_phases=False,
        worker=dict(checkpoint_dir=checkpoint,batch_size=32,global_batches=48,threads=2,warmup=4))
    atomic_json(root/'calibration_protocol.json',protocol)
    sources=[Path(__file__),repo/'scripts/qikt_switch/train_gru_data.py',repo/'scripts/qikt_switch/gru_data_recipes.py',repo/'scripts/qikt_switch/run_gru_data_family.py']
    atomic_json(root/'source_manifest.json',{str(p):digest(p) for p in sources})
    if a.validate:
        child={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(repo),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
        with (root/'unit_tests.log').open('w') as log:subprocess.run([sys.executable,'-m','pytest',str(repo/'tests/test_gru_data_recipes.py'),'-q'],cwd=repo,env=child,stdout=log,stderr=log,check=True)
        with (root/'cpu_preflight.log').open('w') as log:subprocess.run([sys.executable,str(repo/'scripts/qikt_switch/preflight_gru_data.py'),'--root',str(root)],cwd=repo,env=child,stdout=log,stderr=log,check=True)
    if a.prepare_only:print(json.dumps(design,ensure_ascii=False,indent=2));return
    if not (root/'cpu_preflight.json').exists() or not json.loads((root/'cpu_preflight.json').read_text())['passed']:raise ValueError('Run --validate before submitting GPU work')
    if (root/'queue.json').exists():raise ValueError('Queue already submitted: inspect instead of duplicating')
    env={**os.environ,'TS_SOCKET':'/tmp/pykt-gru-data-v1-20261115.sock'}
    subprocess.run(['tsp','-S','1'],env=env,check=True);jobs=[]
    common=['env','PYTHONPATH='+str(repo),'CUDA_LAUNCH_BLOCKING=1','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2',sys.executable]
    cmd=['tsp','-L','gru-data-calibration']+common+[str(repo/'scripts/qikt_switch/gru_data_queue_gate.py'),'--root',str(root)]
    jid=int(subprocess.check_output(cmd,env=env,text=True).strip());jobs.append(dict(id=jid,kind='calibration',command=cmd))
    baseline_job=None
    for name in families:
        # Every task is gated by successful resource calibration; D0 precedes the rest by queue order.
        dependency=jid if name=='D0_native' else baseline_job
        cmd=['tsp','-D',str(dependency),'-L',name]+common+[str(repo/'scripts/qikt_switch/run_gru_data_family.py'),'--root',str(root),'--family',name]
        job=int(subprocess.check_output(cmd,env=env,text=True).strip());jobs.append(dict(id=job,family=name,command=cmd,dependency=dependency))
        if name=='D0_native':baseline_job=job
    atomic_json(root/'queue.json',dict(socket=env['TS_SOCKET'],jobs=jobs,submitted=time.time(),maximum_trainings=sum(len(f['strengths']) for f in families.values()),pending_conditional=design['pending_conditional']))
    print('Submitted',len(jobs),'jobs; max scientific trainings',sum(len(f['strengths']) for f in families.values()),flush=True)


if __name__=='__main__':main()
