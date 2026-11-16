"""CPU-only final audit of the bounded AKT discovery batch."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prediction_progress import atomic_json, digest
from report_akt_campaign import render


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    families=['baseline','mtkt_time','ukt_cov','lef_additive','mtkt_cic'];problems=[];counts={};audits=[]
    for family in families:
        path=root/'families'/family/'state.json'
        if not path.exists():problems.append(f'{family}: state missing');continue
        state=json.loads(path.read_text());counts[family]=len(state['rounds'])
        if state['status']!='completed':problems.append(f'{family}: {state["status"]}')
    basepath=root/'runs/baseline_r1/strict_validation/window_predictions.tsv'
    baseline=pd.read_csv(basepath,sep='\t') if basepath.exists() else None
    for path in sorted((root/'runs').glob('*/strict_validation/result.json')):
        result=json.loads(path.read_text());run=path.parents[1];frame=pd.read_csv(path.parent/'window_predictions.tsv',sep='\t')
        tr=json.loads((run/'training_complete.json').read_text())
        if digest(run/'best_model.ckpt')!=tr['weights_sha256']:problems.append(f'{run.name}: selected weights changed')
        identity=json.loads((run/'identity.json').read_text())
        snap=list((run/'source_snapshot').glob('*'))
        if not all(any(digest(p)==sha for p in snap) for sha in identity['sources'].values()):problems.append(f'{run.name}: source snapshot incomplete')
        if baseline is not None:
            keys=['orirow','qidx','late_trues','questions','concepts']
            if not frame[keys].astype(str).equals(baseline[keys].astype(str)):problems.append(f'{run.name}: target alignment differs')
        seq=[]
        for uid,g in frame.groupby('orirow'):
            n=len(g);positive=int(g.late_trues.sum())
            if n>=20 and min(positive,n-positive)>=5:seq.append(float(roc_auc_score(g.late_trues,g.late_mean)))
        seq=np.asarray(seq);recomputed=dict(pooled=float(roc_auc_score(frame.late_trues,frame.late_mean)),
            N=len(seq),mean=float(seq.mean()),std=float(seq.std(ddof=0)),range=float(np.ptp(seq)))
        expected=result['cohorts']['primary_20_5']
        for field in ['N','mean','std','range']:
            if abs(recomputed[field]-expected[field])>1e-12:problems.append(f'{run.name}: {field} differs')
        if abs(recomputed['pooled']-result['validation_question_auc'])>1e-12:problems.append(f'{run.name}: pooled differs')
        if result['windowauclate_mean'] is not None:problems.append(f'{run.name}: development metric mislabeled formal')
        audits.append(dict(run=run.name,metrics=recomputed,result_sha256=digest(path),
            prediction_sha256=digest(path.parent/'window_predictions.tsv')))
    audit=dict(passed=not problems,problems=problems,training_counts=counts,raw_prediction_audits=audits,
        scope='Bounded discovery batch; not evidence of cross-seed stability or formal test success')
    atomic_json(root/'final_audit.json',audit)
    if problems:raise RuntimeError('; '.join(problems))
    render(root)
    summary=json.loads((root/'summary.json').read_text());candidates=[]
    for r in summary['results']:
        b=r.get('balance')
        if b and b['exploratory_candidate_pass']:
            candidates.append(dict(run=r['run'],scale=r['scale'],
                std_reduction_percent=-100*b['deltas']['std_ddof0']/b['baseline']['std_ddof0'],
                range_reduction_percent=-100*b['deltas']['range']/b['baseline']['range'],
                declined=b['worsened'],declined_over_001=b['decline_counts']['0.01']))
    atomic_json(root/'campaign_complete.json',dict(completed=True,training_counts=counts,candidates=candidates,
        cross_seed_verified=False,formal_test_evaluated=False,automatic_expansion=False))
    lines=['# AKT 机制迁移 V1：批次复盘','',f'已完成 {sum(counts.values())} 个训练及严格开发评估；每方向最多三轮，首个初步候选出现后暂停。原始预测重算与选中权重/源码身份审计已通过。','',
           '完整绝对值、baseline及改动说明见 [01_结果汇总.md](01_结果汇总.md)。','',
           '## 初步候选','']
    if not candidates:lines.append('本批没有同时满足全部均衡与性能保护条件的候选。个别指标改善不能当成方向整体成功；下一步需根据逐序列退化重新设计，不自动扩大参数网格。')
    for c in candidates:lines.append(f"- {c['run']}（scale={c['scale']}）：标准差缩减{c['std_reduction_percent']:.3f}%，极差缩减{c['range_reduction_percent']:.3f}%；仍有{c['declined']}条序列退化，其中{c['declined_over_001']}条下降超过0.01。")
    lines+=['','这些是同一个开发fold/seed的探索结果；存在多轮参数筛选偏差。尚无跨seed稳定性、正式windowauclate_mean或所有序列不退化的证明。按用户约定记录暂停，不自动启动稳定性/peiyou复验。','']
    Path('docs/AKT公平性机制迁移/03_批次复盘.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
