"""Bounded new data families and genuine training-pool outer-fold diagnostics."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import pandas as pd
from cooperative_process import run_cooperative
from prediction_progress import atomic_json
from compare_validation import compare
from sequence_balance_metrics import assess_balance
from container_memory_budget import container_budget


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--family',required=True);a=p.parse_args()
    root=a.root.resolve();design=json.loads((root/'design.json').read_text());family=design['families'][a.family]
    folder=root/'families'/a.family;folder.mkdir(parents=True,exist_ok=True);state=dict(status='running',pid=os.getpid(),started=time.time(),rounds=[])
    atomic_json(folder/'state.json',state);scripts=Path(__file__).resolve().parent
    try:
        for i,strength in enumerate(family['strengths'],1):
            out=root/'runs'/f'{a.family}_r{i}';out.mkdir(parents=True,exist_ok=True)
            spec=dict(output=str(out),baseline_checkpoint=design['baseline_checkpoint'],recipe=family['recipe'],strength=strength,seed=42,**family.get('split',{}))
            path=out/'spec.json'
            if path.exists() and json.loads(path.read_text())!=spec:raise ValueError('Existing spec differs')
            atomic_json(path,spec)
            if not (out/'training_complete.json').exists():
                budget=container_budget();atomic_json(out/'admission.json',budget)
                if budget['conservative_available_gib']<8:raise RuntimeError('Insufficient conservative container headroom')
                with (out/'training.log').open('a') as log:
                    run_cooperative([sys.executable,str(scripts/'train_gru_data.py'),'--spec',str(path)],stdout=log,stderr=log,check=True)
            if family.get('oof'):
                target=out/'native_oof'
                if not (target/'validation_results.json').exists():
                    with (out/'evaluation.log').open('a') as log:
                        run_cooperative([sys.executable,str(scripts/'evaluate_validation.py'),'--checkpoint-dir',str(out),'--output-dir',str(target),'--device','cuda','--batch-size','32'],stdout=log,stderr=log,check=True)
                record=dict(round=i,run=str(out),oof=True,completed=True,outer_fold=family['split']['evaluation_fold'])
            else:
                target=out/'validation_window'
                if not (target/'validation_window_results.json').exists():
                    with (out/'evaluation.log').open('a') as log:
                        run_cooperative([sys.executable,str(scripts/'evaluate_window.py'),'--checkpoint-dir',str(out),'--output-dir',str(target),'--device','cuda','--source','validation','--batch-size','32','--checkpoint-batches','64','--resume'],stdout=log,stderr=log,check=True)
                bp=out/'balance.json'
                if bp.exists():record=json.loads(bp.read_text())
                else:
                    base=pd.read_csv(design['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str});current=pd.read_csv(target/'window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str})
                    comparison,paired=compare(base,current,500,metric_key='validation_window_auc');record=assess_balance(paired,comparison['pooled_delta'])
                    d=record['deltas'];record['weak20_candidate']=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0))
                    record.update(round=i,strength=strength,run=str(out),formal_windowauclate_mean=None)
                    paired.to_csv(out/'paired_orirow.csv');atomic_json(bp,record)
                if not family.get('control'):
                    from gru_data_controls import control_assessment
                    control=root/'runs/S0_uniform_r1/validation_window';summary=json.loads((control/'validation_window_results.json').read_text())
                    paired=pd.read_csv(out/'paired_orirow.csv').set_index('orirow');seq=pd.read_csv(control/'orirow_auc.csv')
                    own=json.loads((target/'validation_window_results.json').read_text())
                    record['matched_control']=control_assessment(paired,seq,own['validation_window_auc'],summary['validation_window_auc'])
                    record['weak20_candidate']=record['weak20_candidate'] and record['matched_control']['passed'];atomic_json(bp,record)
            state['rounds'].append(record);atomic_json(folder/'state.json',state)
            if record.get('weak20_candidate') and not family.get('control'):
                state['stop_reason']='First weak20 point candidate recorded; remaining strengths paused';break
        state.update(status='completed',ended=time.time());atomic_json(folder/'state.json',state)
    except BaseException as e:
        state.update(status='stopped' if isinstance(e,SystemExit) and e.code==130 else 'failed',error=repr(e),ended=time.time());atomic_json(folder/'state.json',state);raise


if __name__=='__main__':main()
