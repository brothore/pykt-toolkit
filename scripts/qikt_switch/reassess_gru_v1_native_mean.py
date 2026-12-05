"""Reassess completed V1 using cached predictions, never retrain/rerun models."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from gru_data_v2_evaluation import canonicalize
from sequence_balance_metrics import assess_balance
from gru_data_controls import control_assessment
from prediction_progress import atomic_json,digest


def control_for(name):
    if name.startswith(('D0_','S0_','E0_')) or '_control' in name:return None
    family,round_text=name.rsplit('_r',1);index=int(round_text)-1
    if family in ['S1_low_state','S2_turn','C1_curriculum','N4_uid_balance','N5_rare']:return 'S0_uniform_r1'
    if family=='E1_expert':return 'E0_replay_control'
    if family=='WB':return 'WB_control_'+str([64,32,96][index])
    if family in ['WS20','WS50','WR']:return 'WV_control_m'+str([10,25,50][index])
    if family=='WP':return 'WP_static_control'
    if family=='GS':return 'GS_control_m'+str([5,10,20][index])
    raise ValueError('Unmapped historical control: '+name)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());old=Path(plan['previous_root']);out=root/'v1_native_reassessment';out.mkdir(exist_ok=True);deadline=time.time()+86400
    while not (root/'all_native_windows/ready.json').exists():
        status=root/'all_native_windows/progress.json'
        if status.exists() and json.loads(status.read_text()).get('status')=='failed':raise ValueError('Full native-window input audit failed')
        if time.time()>deadline:raise TimeoutError('Full native-window audit not ready within24h')
        time.sleep(10)
    base=pd.read_csv(root/'baseline_eval/window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str}).sort_values(['orirow','qidx']).reset_index(drop=True);baseline=json.loads((root/'baseline_eval/all_results.json').read_text());bseq=pd.read_csv(root/'baseline_eval/orirow_auc.csv').set_index('orirow');converted={};sources={}
    for balance in sorted((old/'runs').glob('*/balance.json')):
        run=balance.parent;stats=json.loads((run/'training_stats.json').read_text());dest=out/run.name;dest.mkdir(exist_ok=True)
        converted[run.name]=canonicalize(run/'validation_window/window_predictions.tsv',dest,root,stats['completed_epochs'],stats['selected_epoch']);sources[run.name]=digest(run/'balance.json')
        atomic_json(out/'progress.json',dict(phase='standard_mean_conversion',completed=len(converted),total=49))
    manifest=json.loads((old/'data_report_manifest.json').read_text());descriptions={trial['id']:trial['description'] for trial in manifest['trials']}
    rows=[];candidates=[]
    for name,result in converted.items():
        dest=out/name;frame=pd.read_csv(dest/'window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str}).sort_values(['orirow','qidx']).reset_index(drop=True);required=['orirow','qidx','late_trues','questions','concepts']
        if not base[required].astype(str).equals(frame[required].astype(str)):raise ValueError('Historical target identity differs: '+name)
        seq=pd.read_csv(dest/'orirow_auc.csv').set_index('orirow');paired=seq.join(bseq.auc.rename('baseline_auc'));paired['delta_auc']=paired.auc-paired.baseline_auc
        balance=assess_balance(paired,result['windowauclate_mean']-baseline['windowauclate_mean']);d=balance['deltas'];control_name=control_for(name)
        point=bool(d['fixed_baseline_bottom20_mean']>0 and d['own_bottom20_mean']>0 and d['pooled_auc']>=0 and d['macro_auc']>=0 and d['fixed_baseline_top25_mean']>=0 and not(d['std_ddof0']>0 and d['range']>0))
        if control_name:
            control=converted[control_name];assessment=control_assessment(paired,pd.read_csv(out/control_name/'orirow_auc.csv'),result['windowauclate_mean'],control['windowauclate_mean']);balance['matched_control']=assessment;point=point and assessment['passed']
        else:point=False
        balance.update(weak20_candidate=point,metric='windowauclate_mean',split='development',historical_training_unchanged=True);atomic_json(dest/'balance_native_mean.json',balance)
        if point:candidates.append(name)
        rows.append([name,descriptions[name],str(result['completed_epochs'])+'/'+str(result['selected_epoch']),f"{result['windowauclate_mean']:.9f}",f"{balance['candidate']['macro_auc']:.9f}",f"{balance['candidate']['std_ddof0']:.9f}",f"{balance['candidate']['range']:.9f}",f"{d['fixed_baseline_bottom20_mean']:+.6f}",f"{d['own_bottom20_mean']:+.6f}",str(balance['improved'])+'/'+str(balance['worsened'])+'/'+str(balance['tied']),control_name or '对照配置','初步候选' if point else '未通过' if control_name else '参考，不评优化'])
        atomic_json(out/'progress.json',dict(phase='paired_reassessment',completed=len(rows),total=len(converted)))
    bc=baseline['cohorts']['primary_20_5'];lines=['# 第一轮标准口径补充复核','',f'复用了V1全部{len(rows)}项开发预测，未重训、未重新推理这些配置。B0另做一次完整原生evaluate_question核验；所有原生窗口输入与绝对目标映射另经全量审计。','',
        '本表为开发验证集nips_task34/fold0/seed42的`all_results.json.windowauclate_mean`，不是正式测试成绩。标准入口已新增联合KC QIKT分支，late_mean使用与原late_fusion一致的Python round4。旧02/09等报告保留其原始未舍入口径，不回写。','',
        f'通过本批全部点候选条件：{len(candidates)}项'+('（'+ '、'.join(candidates)+'）' if candidates else '。')+' 这仍是单seed探索复核，不等于稳定或显著收益。',
        '', '| 配置 | 做了什么 | 完成/选中epoch | 开发windowauclate_mean | 序列宏AUC | 标准差 | 极差 | 固定弱20% Δ | 自身弱20% Δ | 提升/下降/持平 | 匹配对照 | 判断 |','|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|',
        f"| B0 | 原始题目/KC双GRU，无数据改动 | 27/17 | {baseline['windowauclate_mean']:.9f} | {bc['mean']:.9f} | {bc['std']:.9f} | {bc['range']:.9f} | +0.000000 | +0.000000 | 0/0/773 | 原基线 | 参考 |"]
    bases={3:baseline['windowauclate_mean'],4:bc['mean'],5:bc['std'],6:bc['range']}
    for column in [3,4,5,6,7,8]:
        values=[float(row[column]) for row in rows];best=(min if column in [5,6] else max)(values)
        for row,value in zip(rows,values):
            if value==best:row[column]='**'+row[column]+'**'
            if column in bases:
                change=(value/bases[column]-1)*100
                row[column]+='<br>'+((('↑' if change<0 else '↓' if change>0 else '→')+f'{abs(change):.3f}%') if column in [5,6] else f'{change:+.3f}%')
    lines+=['| '+' | '.join(row)+' |' for row in rows];lines+=['','AUC幅度为相对新口径B0的变化；标准差/极差缩减用↑、扩大用↓。粗体是该列显示数值最优，不代表联合推荐。','', '固定弱155条成员与旧未舍入口径一致，逐条AUC因舍入产生并列可能变化，所以标准差、极差和各配置的保护判断也必须重新计算，而非只替换总体AUC列。','',
        '本复核不改变V1当时的训练和停止规则，不因为事后口径复核自动补跑旧方向；下一轮独立方案见10，结果见11。完整原始记录与受益/退化群体仍保留于02、08。','']
    report=Path(__file__).resolve().parents[2]/'docs/QIKT_GRU_弱20训练数据研究/14_V1标准口径补充复核.md';report.write_text('\n'.join(lines))
    atomic_json(out/'completed.json',dict(comparisons=len(rows),point_candidates=candidates,split='development',old_sources=sources,report_sha256=digest(report),all_native_audit_sha256=digest(root/'all_native_windows/ready.json'),no_training_or_model_inference_repeated=True))


if __name__=='__main__':main()
