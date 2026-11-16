"""Matched history-view controls and bounded mixture iterations."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
import pandas as pd
from compare_validation import compare
from sequence_balance_metrics import assess_balance
from gru_data_controls import control_assessment
from prediction_progress import atomic_json,digest
from cooperative_process import run_cooperative
from container_memory_budget import container_budget


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--family',choices=['WB','WS20','WS50','WR','WP','GS'],required=True);a=p.parse_args();root=a.root.resolve();scripts=Path(__file__).resolve().parent
    plan=json.loads((root/'design.json').read_text());state=dict(status='running',family=a.family,rounds=[],started=time.time());folder=root/'window_campaign'/a.family;folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'state.json',state)
    try:
        deadline=time.time()+86400
        while not (root/'generated/views_ready.json').exists():
            failure=root/'generated/preparation_failed.json'
            if failure.exists():raise ValueError('Data-view preparation failed')
            if time.time()>deadline:raise TimeoutError('View preparation gate exceeded24h')
            time.sleep(10)
        data=json.loads((root/'generated/views_ready.json').read_text());base=pd.read_csv(plan['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str})
        extra_kind={'WP':'progressive','GS':'simulation'}.get(a.family)
        if extra_kind:
            while not (root/'generated'/f'{extra_kind}_ready.json').exists():
                if (root/'generated'/f'{extra_kind}_failed.json').exists():raise ValueError(extra_kind+' preparation failed')
                if time.time()>deadline:raise TimeoutError(extra_kind+' preparation exceeded24h')
                time.sleep(10)
            data=json.loads((root/'generated'/f'{extra_kind}_ready.json').read_text())
        rounds=[(64,.1),(32,.1),(96,.1)] if a.family=='WB' else [(5,.1),(3,.1),(10,.1)] if a.family=='WP' else [(25,.05),(0,.1),(50,.2)] if a.family=='GS' else [(None,.1),(None,.25),(None,.5)]
        def execute(name,view,mix,is_control,schedule=None):
            if container_budget()['conservative_available_gib']<8:raise ValueError('Insufficient memory budget')
            out=root/'runs'/name;out.mkdir(exist_ok=True)
            with (out/'.controller.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                v=data['views'][view]
                inputs=[v]+([data['views'][n] for n in ['related199','partial199','full199']] if schedule else [])
                for item in inputs:
                    if digest(Path(item['csv']))!=item['csv_sha256'] or digest(Path(item['audit']))!=item['audit_sha256']:raise ValueError('Accepted derived data identity changed')
                spec=dict(output=str(out),baseline_checkpoint=plan['baseline_checkpoint'],view_file=v['csv'],view_audit=v['audit'],mix=mix,
                    view_name=view,is_control=is_control,description='原始训练与真实历史多视图按整批混合；原标签保持，当前题不看未来，固定每epoch5982次抽样')
                if a.family=='GS':spec['description']='原生真实数据＋小比例训练统计模拟学生；模拟标签单独标记；匹配相同真实模板回放对照'
                if schedule:spec['view_schedule']=dict(mode=schedule[0],horizon=schedule[1],views=[data['views'][n] for n in ['related199','partial199','full199']])
                sp=out/'spec.json'
                if sp.exists() and json.loads(sp.read_text())!=spec:raise ValueError('Shared control configuration changed')
                atomic_json(sp,spec)
                with (out/'training.log').open('a') as log:
                    if not (out/'preflight.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_views.py'),'--spec',str(sp),'--preflight-only'],stdout=log,stderr=log,check=True)
                    if not (out/'training_complete.json').exists():run_cooperative([sys.executable,str(scripts/'train_gru_views.py'),'--spec',str(sp)],stdout=log,stderr=log,check=True)
                dest=out/'validation_window'
                if not (dest/'validation_window_results.json').exists():
                    with (out/'evaluation.log').open('a') as log:run_cooperative([sys.executable,str(scripts/'evaluate_window.py'),'--checkpoint-dir',str(out),'--output-dir',str(dest),'--source','validation','--device','cuda','--batch-size','32','--checkpoint-batches','64','--resume'],stdout=log,stderr=log,check=True)
                bp=out/'balance.json'
                if bp.exists():result=json.loads(bp.read_text())
                else:
                    frame=pd.read_csv(dest/'window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str});comp,pair=compare(base,frame,500,metric_key='validation_window_auc');result=assess_balance(pair,comp['pooled_delta']);d=result['deltas']
                    result.update(run=str(out),weak20_candidate=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0)))
                    pair.to_csv(out/'paired_orirow.csv');atomic_json(bp,result)
                return result
        for i,(targets,mix) in enumerate(rounds,1):
            schedule=None;control_schedule=None
            if a.family=='WP':
                control_name='WP_static_control';view=control_view='full199';schedule=('progressive',targets);control_schedule=('static',5)
            elif a.family=='GS':control_name=f'GS_control_m{round(100*mix)}';view=f'simulator_p{targets}';control_view='real_weak_templates'
            elif targets is not None:control_name=f'WB_control_{targets}';view=f'boundary_{targets}';control_view=f'boundary_control_{targets}'
            else:control_name=f'WV_control_m{round(100*mix)}';view={'WS20':'history20','WS50':'history50','WR':'related199'}[a.family];control_view='full199'
            control=execute(control_name,control_view,mix,True,control_schedule);result=execute(f'{a.family}_r{i}',view,mix,False,schedule)
            out=Path(result['run']);cp=Path(control['run'])/'validation_window';cv=json.loads((out/'validation_window/validation_window_results.json').read_text());bv=json.loads((cp/'validation_window_results.json').read_text())
            result['matched_control']=control_assessment(pd.read_csv(out/'paired_orirow.csv').set_index('orirow'),pd.read_csv(cp/'orirow_auc.csv'),cv['validation_window_auc'],bv['validation_window_auc'])
            result['weak20_candidate']=result['weak20_candidate'] and result['matched_control']['passed'];atomic_json(out/'balance.json',result)
            state['rounds'].append(dict(round=i,run=str(out),control=control['run'],candidate=result['weak20_candidate']));atomic_json(folder/'state.json',state)
            if result['weak20_candidate']:state['stop_reason']='First candidate recorded; remaining mixtures/target blocks paused';break
        state.update(status='completed',ended=time.time());atomic_json(folder/'state.json',state)
    except BaseException as e:
        state.update(status='stopped' if isinstance(e,SystemExit) and e.code==130 else 'failed',error=repr(e),ended=time.time());atomic_json(folder/'state.json',state);raise


if __name__=='__main__':main()
