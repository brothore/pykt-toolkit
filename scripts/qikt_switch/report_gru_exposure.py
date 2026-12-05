"""Project adapter for the fixed fairness-report skill, exposure campaign."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prediction_progress import atomic_json
from report_gru_uid_pairs import prepare as prepare_pair_report


def description(spec):
    scope={'all':'全部训练UID','weak_oof':'训练内OOF弱20%'}
    return f"相关历史每{spec['aux_every']}步辅助一次，辅助范围={scope[spec['aux_scope']]}；片段内排序{spec['strength']}作用于{scope[spec['pair_scope']]}；KL={spec['anchor']}"


def prepare(root):
    manifest=prepare_pair_report(root);m=json.loads(manifest.read_text());plan=json.loads((root/'plan.json').read_text());section=m['sections'][0]
    m['title']='V2.4：大跨度真实历史曝光与OOF定向补弱的开发结果';section['title']='原始baseline、匹配RF_r2及全部新方案'
    m['method_notes']=[
        'nips_task34/fold0/seed42开发验证，正式测试不参与选择；主指标从各项all_results.json.windowauclate_mean读取。',
        '双GRU结构、原生全部目标、batch32、长度200、原验证选模和早停保留；对比辅助曝光频率、去KL和训练内部OOF选择性新增监督。',
        'X2/X1把相关历史辅助频率从每10步一次提高到每2步/每步；NK只去KL。辅助损失权重仍0.1，片段内排序系数0.1。',
        'TP仅向训练内OOF弱618 UID加排序；TA额外历史池只取这618 UID、频率每2步；TC结合二者。所有原生BCE覆盖保留。',
        'OOF弱组仅来自训练fold1-4的独立外层预测，启动时校验源哈希、训练集合与验证零交集；不使用开发弱155 UID训练或路由。',
        '候选通过B0保护及A0、配置列出的匹配对照；R保留报告，但不要求同时支配所有不同侧重点的历史模型。旧候选标签不回写。',
        '一阶段有候选则跳过二阶段；失败/停止的前置不能放行；最多6项新训练，当前是有界探索而非无限自动研究。',
        '损失、梯度和采样RNG的默认路径一致性测试通过；选择性排序对未选UID没有直接排序梯度，不代表共享参数对它们完全无间接影响。',
        '曝光负载不同须按整批吞吐评估；正常异步CUDA、完整epoch检查点、双采样RNG保留。单seed改善不等于稳定，弱组绝对+0.005仍为实质幅度参考。',
    ]
    for trial in m['trials'][2:]:
        spec=json.loads((root/'runs'/trial['id']/'spec.json').read_text());trial['description']=description(spec)
    labels={t['id']:t['description'] for t in m['trials']}
    for comparison in section['comparisons'][1:]:
        comparison['label']=comparison['description']=labels[comparison['candidate']]
    def control(tid,folder,label):
        folder=Path(folder);dest=folder/'validation_window';r=json.loads((dest/'all_results.json').read_text());s=json.loads((folder/'training_stats.json').read_text());c=r['cohorts']['primary_20_5']
        m['trials'].append(dict(id=tid,model='qikt_mamba',family='复用对照',description=label,seed=42,epochs=s['completed_epochs'],selected_epoch=s['selected_epoch'],predictions=str(dest/'window_predictions.tsv'),all_results_json=str(dest/'all_results.json'),evidence_files=[str(folder/'config.json'),str(folder/'balance.json')],expected_metrics=dict(pooled_auc=r['windowauclate_mean'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    control('RF2_reference',plan['constant_pair_control'],'匹配RF_r2：每10步相关历史辅助0.1＋全体片段内排序0.1＋KL0.02；直接复用')
    control('R_reference',plan['related_control'],'历史R候选：相关历史辅助0.1每10步一次＋KL0.02，无新增排序；仅作参照')
    for path in sorted((root/'runs').glob('*/balance.json')):
        b=json.loads(path.read_text());checks=b.get('matched_controls',[]);names=['A0']+plan['families'][path.parent.name]['controls']
        for name,check in zip(names,checks):
            failed=[key for key,ok in check['checks'].items() if not ok]
            m['status_notes'].append(f"{path.parent.name}相对{name}：{'通过' if check['passed'] else '未通过'}；未通过项={','.join(failed) or '无'}。")
    section['trials']=[t['id'] for t in m['trials']];atomic_json(manifest,m);return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root);repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/29_V24结果汇总.md')],check=True)


if __name__=='__main__':main()
