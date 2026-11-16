"""OOF prerequisite -> weak expert -> gated real-data distillation, bounded."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from audit_inputs import sequence_metrics
from compare_validation import compare
from cooperative_process import run_cooperative
from prediction_progress import atomic_json,digest
from sequence_balance_metrics import assess_balance


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();scripts=Path(__file__).resolve().parent
    root.joinpath('expert_phase').mkdir(exist_ok=True);stage=root/'expert_phase';design=json.loads((root/'design.json').read_text());state=dict(status='running',phase='waiting_oof',rounds=[]);atomic_json(stage/'state.json',state)
    try:
        deadline=time.time()+86400
        while True:
            states=[]
            for f in [1,2,3,4]:
                p=root/'families'/f'OOF{f}'/'state.json';s=json.loads(p.read_text()) if p.exists() else {'status':'queued'};states.append(s)
                if s['status'] in ['failed','stopped']:raise RuntimeError('OOF prerequisite failed/stopped; no automatic teacher fallback')
            if all(s['status']=='completed' for s in states):break
            if time.time()>deadline:raise TimeoutError('OOF preparation exceeded bounded wait')
            time.sleep(10)
        inputs=[root/'runs'/f'OOF{f}_r1/native_oof/validation_predictions.tsv' for f in [1,2,3,4]]
        frames=[pd.read_csv(p,sep='\t',dtype={'questions':str,'concepts':str}) for p in inputs]
        oof=pd.concat(frames,ignore_index=True)
        if oof.duplicated(['orirow','qidx']).any():raise ValueError('OOF targets overlap')
        _,seq=sequence_metrics(oof);eligible=seq[(seq.n>=20)&(seq.minority>=5)].sort_values(['auc','orirow'],kind='stable');weak=eligible.head(int(np.ceil(.2*len(eligible))))
        wp=stage/'weak_training_uids.json';atomic_json(wp,dict(weak_uids=weak.orirow.astype(int).tolist(),eligible_training_sequences=len(eligible),weak_sequences=len(weak),
            inputs={str(p):digest(p) for p in inputs},fold0_used=False,scope='Training-only outer predictions; each model uses two training folds and a distinct third inner selection fold'))
        base=pd.read_csv(design['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str})
        def trial(name,settings):
            from container_memory_budget import container_budget
            if container_budget()['conservative_available_gib']<8:raise RuntimeError('Insufficient conservative host memory for teacher load')
            out=root/'runs'/name;out.mkdir(exist_ok=True);spec=dict(output=str(out),baseline_checkpoint=design['baseline_checkpoint'],weak_uids=str(wp),**settings)
            sp=out/'spec.json'
            if sp.exists() and json.loads(sp.read_text())!=spec:raise ValueError('Specialist spec changed')
            atomic_json(sp,spec)
            with (out/'training.log').open('a') as log:
                if not (out/'preflight.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_specialist.py'),'--spec',str(sp),'--preflight-only'],stdout=log,stderr=log,check=True)
                if not (out/'training_complete.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_specialist.py'),'--spec',str(sp)],stdout=log,stderr=log,check=True)
            target=out/'validation_window'
            if not (target/'validation_window_results.json').exists():
                with (out/'evaluation.log').open('a') as log:run_cooperative([sys.executable,str(scripts/'evaluate_window.py'),'--checkpoint-dir',str(out),'--output-dir',str(target),'--source','validation','--device','cuda','--batch-size','32','--checkpoint-batches','64','--resume'],stdout=log,stderr=log,check=True)
            current=pd.read_csv(target/'window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str});comparison,paired=compare(base,current,500,metric_key='validation_window_auc');result=assess_balance(paired,comparison['pooled_delta']);d=result['deltas']
            result.update(run=str(out),weak20_candidate=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0)))
            paired.to_csv(out/'paired_orirow.csv');atomic_json(out/'balance.json',result);state['rounds'].append(dict(name=name,result=str(out/'balance.json')));atomic_json(stage/'state.json',state)
            return result
        state['phase']='matched_warm_replay_control';atomic_json(stage/'state.json',state)
        control=trial('E0_replay_control',dict(expert_fraction=0,distill_weight=0))
        selected=None;state['phase']='weak_expert';atomic_json(stage/'state.json',state)
        for i,fraction in enumerate([.5,.8,1.],1):
            result=trial(f'E1_expert_r{i}',dict(expert_fraction=fraction,distill_weight=0))
            # A specialized teacher may sacrifice strong groups, but must really
            # help the fixed weak20 beyond matched extra-training control.
            if result['deltas']['fixed_baseline_bottom20_mean']>=.002 and result['deltas']['fixed_baseline_bottom20_mean']>=control['deltas']['fixed_baseline_bottom20_mean']+.0005:selected=result['run'];break
        if selected:
            state['phase']='real_data_distillation';atomic_json(stage/'state.json',state)
            for i,kd in enumerate([.05,.1,.02],1):
                result=trial(f'E2_distill_r{i}',dict(expert_fraction=0,distill_weight=kd,expert_checkpoint=selected))
                from gru_data_controls import control_assessment
                current=Path(result['run']);ctl=Path(control['run'])/'validation_window'
                pair=pd.read_csv(current/'paired_orirow.csv').set_index('orirow');seq=pd.read_csv(ctl/'orirow_auc.csv')
                cv=json.loads((current/'validation_window/validation_window_results.json').read_text());bv=json.loads((ctl/'validation_window_results.json').read_text())
                result['matched_control']=control_assessment(pair,seq,cv['validation_window_auc'],bv['validation_window_auc'])
                result['weak20_candidate']=result['weak20_candidate'] and result['matched_control']['passed'];atomic_json(current/'balance.json',result)
                if result['weak20_candidate']:break
        state.update(status='completed',phase='review_required',selected_expert=selected,distillation_skipped=not bool(selected),scope='Discovery only; in-sample causal teacher soft targets, real labels retained; stability deferred')
        atomic_json(stage/'state.json',state)
    except BaseException as e:
        state.update(status='stopped' if isinstance(e,SystemExit) and e.code==130 else 'failed',error=repr(e));atomic_json(stage/'state.json',state);raise


if __name__=='__main__':main()
