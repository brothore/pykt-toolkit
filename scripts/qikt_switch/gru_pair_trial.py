"""One immutable pair-training trial, resumable inference, paired controls."""
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prediction_progress import atomic_json,digest
from cooperative_process import run_cooperative
from container_memory_budget import container_budget
from gru_data_v2_evaluation import canonicalize
from compare_validation import compare
from sequence_balance_metrics import assess_balance
from gru_data_controls import control_assessment
from audit_inputs import sequence_metrics


def raw_guard(raw_current,evaluation_root):
    old_plan=json.loads((evaluation_root/'plan.json').read_text());base=pd.read_csv(old_plan['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str});current=pd.read_csv(raw_current,sep='\t',dtype={'questions':str,'concepts':str});keys=['orirow','qidx','late_trues','questions','concepts']
    base=base.sort_values(keys[:2]).reset_index(drop=True);current=current.sort_values(keys[:2]).reset_index(drop=True)
    if not base[keys].astype(str).equals(current[keys].astype(str)):raise ValueError('Raw ranking targets differ')
    _,a=sequence_metrics(base);_,b=sequence_metrics(current);a=a[(a.n>=20)&(a.minority>=5)].set_index('orirow').sort_index();b=b.set_index('orirow').loc[a.index];weak=np.argsort(a.auc.to_numpy(),kind='stable')[:155]
    pooled=float(roc_auc_score(current.late_trues,current.late_mean)-roc_auc_score(base.late_trues,base.late_mean));tail=float((b.auc-a.auc).iloc[weak].mean())
    return dict(pooled_delta=pooled,fixed_weak20_delta=tail,passed=pooled>=-1e-12 and tail>1e-12,scope='Original unrounded predictions; not a rounding-only candidate')


def execute_pair_trial(root,plan,name,mode,strength,keep,controls):
    root=Path(root);evaluation_root=Path(plan['evaluation_root']);out=root/'runs'/name;out.mkdir(parents=True,exist_ok=True);scripts=Path(__file__).resolve().parent
    with (out/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        spec=dict(output=str(out),baseline_checkpoint=plan['baseline_checkpoint'],shared=plan['shared'],mode=mode,strength=strength,keep=keep)
        sp=out/'spec.json'
        if sp.exists() and json.loads(sp.read_text())!=spec:raise ValueError('Immutable pair specification changed')
        atomic_json(sp,spec)
        shared=Path(plan['shared']);accepted=json.loads((shared/'ready.json').read_text())
        if digest(shared/'teacher.pt')!=accepted['artifacts']['teacher.pt']:raise ValueError('Frozen baseline teacher cache differs')
        if not (out/'training_complete.json').exists():
            memory=container_budget();atomic_json(out/'admission.json',memory)
            if memory['conservative_available_gib']<8:raise ValueError('Insufficient container memory budget')
            with (out/'training.log').open('a') as log:
                if not (out/'preflight.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_uid_pairs.py'),'--spec',str(sp),'--preflight-only'],stdout=log,stderr=log,check=True)
                run_cooperative([sys.executable,str(scripts/'train_gru_uid_pairs.py'),'--spec',str(sp)],stdout=log,stderr=log,check=True)
        raw=out/'validation_raw'
        if not (raw/'validation_window_results.json').exists():
            with (out/'evaluation.log').open('a') as log:run_cooperative([sys.executable,str(scripts/'evaluate_window.py'),'--checkpoint-dir',str(out),'--output-dir',str(raw),'--source','validation','--device','cuda','--batch-size','32','--checkpoint-batches','64','--resume'],stdout=log,stderr=log,check=True)
        stat=json.loads((out/'training_stats.json').read_text());ev=canonicalize(raw/'window_predictions.tsv',out/'validation_window',evaluation_root,stat['completed_epochs'],stat['selected_epoch']);bp=out/'balance.json'
        if bp.exists():return json.loads(bp.read_text())
        base=pd.read_csv(plan['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str});frame=pd.read_csv(out/'validation_window/window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str});comparison,paired=compare(base,frame,500,metric_key='windowauclate_mean');balance=assess_balance(paired,comparison['pooled_delta']);d=balance['deltas']
        point=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0));checks=[]
        for control in controls:
            dest=Path(control)/'validation_window';before=json.loads((dest/'all_results.json').read_text());checks.append(control_assessment(paired,pd.read_csv(dest/'orirow_auc.csv'),ev['windowauclate_mean'],before['windowauclate_mean']))
        raw_check=raw_guard(raw/'window_predictions.tsv',evaluation_root)
        balance.update(run=str(out),weak20_candidate=point and all(c['passed'] for c in checks) and raw_check['passed'],matched_controls=checks,raw_guard=raw_check,split='development',metric='windowauclate_mean');paired.to_csv(out/'paired_orirow.csv');atomic_json(bp,balance);return balance
