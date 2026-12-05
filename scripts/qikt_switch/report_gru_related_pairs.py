"""V2.2 report adapter; reuse the fixed fairness reporting engine."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prediction_progress import atomic_json
from report_gru_uid_pairs import prepare as prepare_pair_report


def prepare(root):
    manifest=prepare_pair_report(root)
    m=json.loads(manifest.read_text());plan=json.loads((root/'plan.json').read_text())
    m['title']='V2.2：相关历史补充与序列内排序组合的开发结果'
    section=m['sections'][0];section['title']='B0、A0、R、独立排序对照与全部组合轮次'
    m['method_notes']=[
        'nips_task34/fold0/seed42开发验证；主指标读取各项all_results.json.windowauclate_mean，正式测试不用于选择。',
        '原生全部片段、目标、批次、逻辑batch32、原验证选模与早停保留；每10步额外相关199题历史监督0.1，KL=0.02；再增加同UID排序。',
        '排序只使用原生第一次前向，辅助前向不能覆盖原生排序输出；两个独立采样生成器共同写入完整epoch检查点。',
        '新生产任务CUDA_LAUNCH_BLOCKING=0，旧对照为1；同一B0的同步/异步96步权重哈希一致。执行设置仍是需要披露的差异，短测不覆盖所有未来算子。',
        '各组合需同时通过B0、A0、R及对应旧排序轮次保护检查，并通过未舍入原始总体/固定弱组保护；单seed候选不是稳定结论。',
        'R已是小幅探索候选，直接复用；旧排序9轮已自然完成，直接复用，不为了资源占用重复训练。组合收益不能自动拆分归因于单一组件。',
        '三方向预排同一tsp；每方向最多三轮，初步候选即暂停。弱组绝对提升0.005是实质幅度参考。',
    ]
    for trial in m['trials'][2:]:
        trial['description']='相关历史R＋'+trial['description']
    for comp in section['comparisons'][1:]:
        comp['description']='相关历史R＋'+comp['description'];comp['label']=comp['description']
    def add_control(tid,folder,description):
        folder=Path(folder);dest=folder/'validation_window';r=json.loads((dest/'all_results.json').read_text());s=json.loads((folder/'training_stats.json').read_text());c=r['cohorts']['primary_20_5']
        m['trials'].append(dict(id=tid,model='qikt_mamba',family='复用对照',description=description,seed=42,epochs=s['completed_epochs'],selected_epoch=s['selected_epoch'],predictions=str(dest/'window_predictions.tsv'),all_results_json=str(dest/'all_results.json'),evidence_files=[str(folder/'config.json'),str(folder/'balance.json')],expected_metrics=dict(pooled_auc=r['windowauclate_mean'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    add_control('R_control',plan['related_control'],'相关历史R对照：全部原生监督＋每10步相关历史辅助0.1＋KL0.02；已完成候选复用')
    for balance in sorted((root/'runs').glob('*/balance.json')):
        run=balance.parent.name;old=run[1:];add_control('old_'+old,Path(plan['pair_root'])/'runs'/old,'独立排序匹配对照：'+old+'，无相关历史辅助；已完成模型复用')
    section['trials']=[t['id'] for t in m['trials']]
    atomic_json(manifest,m);return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root);repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/20_V22结果汇总.md')],check=True)


if __name__=='__main__':main()
