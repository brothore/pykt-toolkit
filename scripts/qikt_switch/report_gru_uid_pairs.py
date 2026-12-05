"""Self-contained project report adapter for V2.1 paired training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prediction_progress import atomic_json


def prepare(root):
    plan=json.loads((root/'plan.json').read_text());evaluation_root=Path(plan['evaluation_root']);checkpoint=Path(plan['baseline_checkpoint']);cfg=json.loads((checkpoint/'config.json').read_text())['data_config'];trials=[];comparisons=[]
    def add(tid,dest,description,epochs,selected,evidence):
        result=json.loads((dest/'all_results.json').read_text());c=result['cohorts']['primary_20_5'];trials.append(dict(id=tid,model='qikt_mamba',family=description.split('：')[0],description=description,seed=42,epochs=epochs,selected_epoch=selected,predictions=str(dest/'window_predictions.tsv'),all_results_json=str(dest/'all_results.json'),evidence_files=evidence,
            expected_metrics=dict(pooled_auc=result['windowauclate_mean'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    add('B0',evaluation_root/'baseline_eval','原始双GRU：同一原权重，未重新训练；原生窗口late_mean',27,17,[str(checkpoint/'config.json'),str(evaluation_root/'standard_baseline/certification.json'),str(evaluation_root/'all_native_windows/ready.json')])
    anchor=Path(plan['anchor_control']);s=json.loads((anchor/'training_stats.json').read_text());add('A0',anchor/'validation_window','复用锚定对照：原生全部监督＋B0概率KL0.02，无排序项',s['completed_epochs'],s['selected_epoch'],[str(anchor/'config.json'),str(anchor/'balance.json')])
    comparisons.append(dict(id='A0_reference',baseline='B0',candidate='A0',label='已完成匹配对照，仅作参考',description='旧A0复用，不重复训练、不作为优化候选',evidence_kind='matched_retraining',qualified_candidate=False))
    labels=dict(uid='同UID全部位置配对：允许跨原片段，每UID等权',fragment='仅片段内部配对：保留原生监督，正负题必须同片段',hard='当前排序较差题对：先抽256对，再选低分差题对')
    for p in sorted((root/'runs').glob('*/balance.json')):
        out=p.parent;spec=json.loads((out/'spec.json').read_text());stats=json.loads((out/'training_stats.json').read_text());balance=json.loads(p.read_text());description=labels[spec['mode']]+f"；排序系数={spec['strength']}，每UID最多{spec['keep']}对，KL=0.02"
        add(out.name,out/'validation_window',description,stats['completed_epochs'],stats['selected_epoch'],[str(out/'config.json'),str(out/'identity.json'),str(p)])
        comparisons.append(dict(id=out.name,baseline='B0',candidate=out.name,label=description,description=description,evidence_kind='matched_retraining',qualified_candidate=balance['weak20_candidate']))
    states=[]
    for family in plan['families']:
        p=root/'families'/family/'state.json';s=json.loads(p.read_text()) if p.exists() else dict(status='queued',rounds=[]);states.append(f"{family}：{s['status']}，已完成{len(s.get('rounds',[]))}轮。")
    manifest=dict(title='V2.1：同UID正负题配对的开发结果',candidate_rule='weak20',scope=dict(dataset='nips_task34',fold=0,split='development',evaluation_unit='question',context='原生200题窗口，联合KC预测；native singleton late_mean round4',target_keys=['orirow','qidx'],min_targets=20,min_minority=5,ddof=0),
        raw_sequences=str(Path(cfg['dpath'])/cfg['train_valid_original_file_quelevel']),train_folds=[1,2,3,4],eval_folds=[0],trials=trials,
        sections=[dict(title='原始B0、已完成A0及全部配对轮次',baseline='B0',trials=[t['id'] for t in trials],comparisons=comparisons)],analysis=dict(bootstrap=500,bootstrap_seed=42,rare_quantile=.25,feature_quantile=.75,min_group_n=30,top_k=5,bottom_k=3),
        method_notes=['主指标从各项all_results.json.windowauclate_mean读取，split=development；不是正式测试成绩，正式test不参与训练或选择。',
            '原生全部片段、目标、批次顺序和多头BCE保留，仍用原选模和早停。新增损失只比较同UID正负题的融合logit；推理输出与模型结构不变。',
            'A0复用已完成模型。零排序系数路径调用原函数，零项损失/梯度测试一致；不为复制对照重复训练。',
            '所有候选需同时通过B0和A0；H还需通过U第一轮，并要求原始未舍入总体与固定弱20%也改善，防止仅舍入并列改变造成表面收益。',
            '原生B0全部窗口输入与221348题原始分数已完成原生链路对齐。固定弱155条与未舍入旧口径一致。',
            'U/F只有同系数轮次实际都完成时才作跨片段贡献对比；F的合法UID覆盖可能不同，不能把所有差异仅归因于跨片段。',
            '已有R相关历史探索候选见11，本批不追加其系数或seed复验。单seed点候选不等于弱组绝对0.005的实质目标已经实现。'],status_notes=states)
    path=root/'report_manifest.json';atomic_json(path,manifest);return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root);repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/17_V21结果汇总.md')],check=True)


if __name__=='__main__':main()
