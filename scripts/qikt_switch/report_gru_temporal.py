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
    m['title']='V2.3：排序课程与训练序列校准保护的开发结果'
    section=m['sections'][0];section['title']='B0、A0、R、全程RF及全部课程/校准保护实验'
    m['method_notes']=[
        'nips_task34/fold0/seed42开发验证；主指标来自all_results.json.windowauclate_mean，不使用正式测试选参。',
        '保持双GRU、原生训练覆盖、batch32、长度200、原验证选模门槛与早停。R相关历史辅助0.1每10步一次，B0概率KL0.02。',
        'E仅epoch1-10排序，M仅11-20排序，D从epoch5后渐退到20为零；排序仅片段内部，最大系数0.1。不是事后挑epoch。',
        'K1-K3在全程RF上约束每个训练UID相对B0教师的平均logit变化，系数0.001/0.003/0.01；只在E/M/D均成功且没有候选时执行。',
        '批内均值保护是近似，不保证跨序列AUC不下降；三种课程是阶段假设检验，不能将结果差异直接归给数据不足。',
        '旧B0、A0、R和RF_r2直接复用，候选须通过B0及A0/R/RF的保护和未舍入原始预测保护；弱组绝对0.005仍为实质幅度参考。',
        '正常异步CUDA与V2.2一致；课程系数由epoch纯函数重建，完整epoch检查点保存两个独立采样RNG。',
        '最多6次新训练；第一阶段有候选则第二阶段跳过，前置失败不能视为成功。单seed探索不等于稳定有效。',
    ]
    for trial in m['trials'][2:]:
        spec=json.loads((root/'runs'/trial['id']/'spec.json').read_text())
        label=dict(early='前10轮排序后恢复',middle='第11至20轮排序后恢复',decay='第5轮后渐退至20轮归零',constant='全程排序')[spec['schedule']]
        trial['description']=f"相关历史R＋片段内排序：{label}，最大排序0.1，UID均值约束={spec['mean_anchor']}"
    descriptions={trial['id']:trial['description'] for trial in m['trials']}
    for comp in section['comparisons'][1:]:
        comp['description']=descriptions[comp['candidate']];comp['label']=comp['description']
    def add_control(tid,folder,description):
        folder=Path(folder);dest=folder/'validation_window';r=json.loads((dest/'all_results.json').read_text());s=json.loads((folder/'training_stats.json').read_text());c=r['cohorts']['primary_20_5']
        m['trials'].append(dict(id=tid,model='qikt_mamba',family='复用对照',description=description,seed=42,epochs=s['completed_epochs'],selected_epoch=s['selected_epoch'],predictions=str(dest/'window_predictions.tsv'),all_results_json=str(dest/'all_results.json'),evidence_files=[str(folder/'config.json'),str(folder/'balance.json')],expected_metrics=dict(pooled_auc=r['windowauclate_mean'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    add_control('R_control',plan['related_control'],'相关历史R对照：全部原生监督＋每10步相关历史辅助0.1＋KL0.02；已完成候选复用')
    add_control('RF_control',plan['constant_pair_control'],'全程RF匹配对照：相关历史R＋全程片段内排序0.1；已完成RF_r2复用')
    section['trials']=[t['id'] for t in m['trials']]
    atomic_json(manifest,m);return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root);repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/24_V23结果汇总.md')],check=True)


if __name__=='__main__':main()
