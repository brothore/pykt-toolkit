"""Bounded V2 directions with shared controls and native mean metric output."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
import pandas as pd
from prediction_progress import atomic_json,digest
from cooperative_process import run_cooperative
from container_memory_budget import container_budget
from compare_validation import compare
from sequence_balance_metrics import assess_balance
from gru_data_controls import control_assessment
from gru_data_v2_evaluation import canonicalize


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--family',choices=['A0','P','B','R'],required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());definition=plan['families'][a.family];scripts=Path(__file__).resolve().parent;folder=root/'families'/a.family;folder.mkdir(parents=True,exist_ok=True);state=dict(status='running',family=a.family,started=time.time(),rounds=[]);atomic_json(folder/'state.json',state)
    try:
        canonicalize(plan['baseline_predictions'],root/'baseline_eval',root,27,17);base=pd.read_csv(root/'baseline_eval/window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str})
        views=json.loads((Path(plan['previous_root'])/'generated/views_ready.json').read_text())['views']
        def execute(name,mode,strength):
            out=root/'runs'/name;out.mkdir(parents=True,exist_ok=True)
            with (out/'.controller.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                spec=dict(output=str(out),baseline_checkpoint=plan['baseline_checkpoint'],shared=str(root/'shared'),mode=mode,strength=strength,anchor=plan['anchor'])
                if mode in ['related','full']:
                    view=views['related199' if mode=='related' else 'full199']
                    if digest(Path(view['csv']))!=view['csv_sha256'] or digest(Path(view['audit']))!=view['audit_sha256']:raise ValueError('Accepted view modified')
                    spec.update(view_file=view['csv'],view_audit=view['audit'])
                sp=out/'spec.json'
                if sp.exists() and json.loads(sp.read_text())!=spec:raise ValueError('Existing V2 configuration differs')
                atomic_json(sp,spec)
                if not (out/'training_complete.json').exists():
                    budget=container_budget();atomic_json(out/'admission.json',budget)
                    if budget['conservative_available_gib']<8:raise ValueError('Insufficient memory headroom')
                    with (out/'training.log').open('a') as log:
                        if not (out/'preflight.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_data_v2.py'),'--spec',str(sp),'--preflight-only'],stdout=log,stderr=log,check=True)
                        run_cooperative([sys.executable,str(scripts/'train_gru_data_v2.py'),'--spec',str(sp)],stdout=log,stderr=log,check=True)
                raw=out/'validation_raw'
                if not (raw/'validation_window_results.json').exists():
                    with (out/'evaluation.log').open('a') as log:run_cooperative([sys.executable,str(scripts/'evaluate_window.py'),'--checkpoint-dir',str(out),'--output-dir',str(raw),'--source','validation','--device','cuda','--batch-size','32','--checkpoint-batches','64','--resume'],stdout=log,stderr=log,check=True)
                stats=json.loads((out/'training_stats.json').read_text());ev=canonicalize(raw/'window_predictions.tsv',out/'validation_window',root,stats['completed_epochs'],stats['selected_epoch'])
                bp=out/'balance.json'
                if bp.exists():return json.loads(bp.read_text())
                frame=pd.read_csv(out/'validation_window/window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str});comparison,paired=compare(base,frame,500,metric_key='windowauclate_mean');result=assess_balance(paired,comparison['pooled_delta']);d=result['deltas']
                result.update(run=str(out),weak20_candidate=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0)),metric='windowauclate_mean',split='development')
                paired.to_csv(out/'paired_orirow.csv');atomic_json(bp,result);return result
        for index,strength in enumerate(definition['strengths'],1):
            controls=[]
            if a.family!='A0':controls.append(execute('A0_r1','anchor',0))
            if a.family=='R':controls.append(execute(f'R_full_control_r{index}','full',strength))
            result=execute(f'{a.family}_r{index}',definition['mode'],strength);out=Path(result['run'])
            if controls:
                checks=[]
                for control in controls:
                    dest=Path(control['run'])/'validation_window';cv=json.loads((out/'validation_window/all_results.json').read_text());bv=json.loads((dest/'all_results.json').read_text())
                    checks.append(control_assessment(pd.read_csv(out/'paired_orirow.csv').set_index('orirow'),pd.read_csv(dest/'orirow_auc.csv'),cv['windowauclate_mean'],bv['windowauclate_mean']))
                result['matched_controls']=checks;result['weak20_candidate']=result['weak20_candidate'] and all(check['passed'] for check in checks);atomic_json(out/'balance.json',result)
            elif definition.get('control'):result['weak20_candidate']=False;atomic_json(out/'balance.json',result)
            state['rounds'].append(dict(round=index,run=str(out),candidate=result['weak20_candidate']));atomic_json(folder/'state.json',state)
            if result['weak20_candidate']:
                state['stop_reason']='First exploratory candidate recorded; remaining strengths paused';break
        state.update(status='completed',ended=time.time());atomic_json(folder/'state.json',state)
    except BaseException as error:
        state.update(status='stopped' if isinstance(error,SystemExit) and error.code==130 else 'failed',error=repr(error),ended=time.time());atomic_json(folder/'state.json',state);raise


if __name__=='__main__':main()
