"""Publish V2 native-mean development results with the project report skill."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prediction_progress import atomic_json


def prepare(root):
    plan=json.loads((root/'plan.json').read_text());checkpoint=Path(plan['baseline_checkpoint']);cfg=json.loads((checkpoint/'config.json').read_text())['data_config'];trials=[];comparisons=[]
    def add(tid,out,description,epochs,selected,evidence):
        result=json.loads((out/'validation_window_results.json').read_text());c=result['cohorts']['primary_20_5']
        trials.append(dict(id=tid,model='qikt_mamba',family=description.split('：')[0],description=description,seed=42,epochs=epochs,selected_epoch=selected,
            predictions=str(out/'window_predictions.tsv'),all_results_json=str(out/'all_results.json'),evidence_files=evidence,
            expected_metrics=dict(pooled_auc=result['windowauclate_mean'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    add('B0',root/'baseline_eval','原始双GRU：同一旧权重，标准题目窗口late_mean规则重新汇总；未重新训练',27,17,[str(checkpoint/'config.json'),str(root/'standard_baseline/certification.json'),str(root/'weak20_identity.json')])
    if (root/'all_native_windows/ready.json').exists():trials[0]['evidence_files'].append(str(root/'all_native_windows/ready.json'))
    labels=dict(anchor='锚定匹配对照：原生全部监督＋B0训练概率KL',prefix='薄弱前缀目标权重：保留原生全部目标，按过去20题历史温和加权',classes='序列内较少类别权重：保留原生全部目标，对较少类别温和加权',related='相关历史额外监督：原生损失保留，每10次更新附加一批相关KC历史',full='完整历史补充匹配对照：相同附加更新位置和目标，使用完整199题历史')
    for path in sorted((root/'runs').glob('*/balance.json')):
        out=path.parent;spec=json.loads((out/'spec.json').read_text());stat=json.loads((out/'training_stats.json').read_text());balance=json.loads(path.read_text());tid=out.name
        description=labels[spec['mode']]+f"；强度={spec['strength']}，固定KL={spec['anchor']}"
        add(tid,out/'validation_window',description,stat['completed_epochs'],stat['selected_epoch'],[str(out/'config.json'),str(path),str(out/'identity.json')])
        comparisons.append(dict(id=tid,baseline='B0',candidate=tid,label=description,description=description,evidence_kind='matched_retraining',qualified_candidate=False if spec['mode'] in ['anchor','full'] else balance['weak20_candidate']))
    states=[]
    for name in plan['families']:
        p=root/'families'/name/'state.json';s=json.loads(p.read_text()) if p.exists() else dict(status='queued',rounds=[])
        states.append(f"{name}：{s['status']}，已完成{len(s.get('rounds',[]))}轮。")
    notes=['本轮all_results.json.windowauclate_mean为fold0开发验证指标，不是正式测试结果；不读取正式test，不用测试结果选参。',
        '原生evaluate_question新增联合KC QIKT题目晚融合分支；每题一个概率，late_mean按原生late_fusion一致的Python round4规则。未把旧总体AUC标量改名。',
        '完整B0原生评估对齐全部221348题目标和原始预测，最大原始分数差0；弱155条与原口径成员完全相同。旧raw预测用于新融合结果，保留两种字段与来源。',
        '原生验证AUC选模与早停不变；报告的开发窗口late_mean不是训练选模指标。全部53次旧训练封存，不因新口径改名回写旧结果。',
        '所有原生片段及目标保留，P/B不重采样；R在10%的更新中加额外监督，多了算量，应与同算量完整历史补充对照比较。',
        '锚定教师是B0在真实训练片段上的训练内因果预测，不是独立OOF教师，也不能保证强组排序不退化。',
        'A0及R完整历史是匹配对照，首次候选必须同时过B0与对应对照；稳定性验证后置。']
    if (root/'all_native_windows/ready.json').exists():notes.append('全量95162个原生窗口、221348个目标题的输入字段、掩码和绝对目标映射已逐项对齐；不是仅抽查后就声称全量核验。')
    manifest=dict(title='训练数据V2：保留全部原生监督的补弱实验',candidate_rule='weak20',scope=dict(dataset='nips_task34',fold=0,split='development',evaluation_unit='question',context='原生200题窗口，联合KC预测；native singleton late_mean round4',target_keys=['orirow','qidx'],min_targets=20,min_minority=5,ddof=0),
        raw_sequences=str(Path(cfg['dpath'])/cfg['train_valid_original_file_quelevel']),train_folds=[1,2,3,4],eval_folds=[0],trials=trials,
        sections=[dict(title='B0与全部V2轮次（开发窗口原生late_mean）',baseline='B0',trials=[t['id'] for t in trials],comparisons=comparisons)],
        analysis=dict(bootstrap=500,bootstrap_seed=42,rare_quantile=.25,feature_quantile=.75,min_group_n=30,top_k=5,bottom_k=3),method_notes=notes,status_notes=states)
    path=root/'report_manifest.json';atomic_json(path,manifest);return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root);repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/11_V2结果汇总.md')],check=True)


if __name__=='__main__':main()
