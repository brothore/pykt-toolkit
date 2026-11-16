"""Portable full report for the weak20 campaign; controls remain explicit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from prediction_progress import atomic_json

LABELS={'native':'原生双GRU重现对照','uniform':'同预算均匀重采样对照','low_state':'对窗口之前低正确率历史温和增采样','turn':'对窗口之前真实正误转折历史增采样',
    'curriculum':'先容易历史、再混合困难历史，始终保留普通样本','rare':'仅训练题频次定义的低频覆盖增采样','uid_balance':'按原始UID片段数修正的有界抽样'}


def prepare(root):
    design=json.loads((root/'design.json').read_text());checkpoint=Path(design['baseline_checkpoint']);base_config=json.loads((checkpoint/'config.json').read_text());data=Path(base_config['data_config']['dpath'])
    baseline_dir=Path(design['baseline_predictions']).parent
    base_result=json.loads((baseline_dir/'validation_window_results.json').read_text())
    trials=[];comparisons=[]
    def add(tid,out,result,description,family,control=False):
        config=json.loads((out/'config.json').read_text());stats=json.loads((out/'training_stats.json').read_text()) if (out/'training_stats.json').exists() else dict(completed_epochs=result['completed_epochs'],selected_epoch=result['selected_epoch'])
        cohorts=result['cohorts']['primary_20_5'];entry=dict(id=tid,model='qikt_mamba/gru',family=family,description=description,
            seed=42,epochs=stats['completed_epochs'],selected_epoch=stats.get('selected_epoch',stats.get('actual_epoch')),predictions=str((out/'validation_window/window_predictions.tsv').resolve()),
            evidence_files=[str((out/'config.json').resolve()),str((out/'validation_window/validation_window_results.json').resolve())],
            expected_metrics=dict(pooled_auc=result['validation_window_auc'],primary_n=cohorts['N'],macro_auc=cohorts['mean'],std_ddof0=cohorts['std'],range=cohorts['range']))
        trials.append(entry)
        if tid!='B0':
            balance=json.loads((out/'balance.json').read_text()) if (out/'balance.json').exists() else {}
            comparisons.append(dict(id=tid,baseline='B0',candidate=tid,label=family+'：'+tid,description=description,evidence_kind='matched_retraining',qualified_candidate=False if control else bool(balance.get('weak20_candidate'))))
        return entry
    # The historical training parent has a nested saved checkpoint directory;
    # its completed prediction view lives alongside round_summary.json.
    base_parent=baseline_dir.parent
    c=base_result['cohorts']['primary_20_5'];trials.append(dict(id='B0',model='qikt_mamba/gru',family='原始基线',description='原题目/KC双独立GRU；原实验完成27轮，选中17轮，未改变训练数据',seed=42,epochs=27,selected_epoch=17,
        predictions=str(Path(design['baseline_predictions']).resolve()),evidence_files=[str(checkpoint/'config.json'),str(baseline_dir/'validation_window_results.json')],expected_metrics=dict(pooled_auc=base_result['validation_window_auc'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    for p in sorted((root/'runs').glob('*/validation_window/validation_window_results.json')):
        out=p.parents[1]
        if not (out/'balance.json').exists():continue
        config=json.loads((out/'config.json').read_text());spec=config.get('data_plan',config.get('data_specialist',config.get('data_views',{})));tid=out.name
        if config['params']['fold']!=0:continue
        if 'data_specialist' in config:
            kd=spec.get('distill_weight',0);fraction=spec.get('expert_fraction',0)
            description=f'从B0选中第17轮权重微调；弱训练片段混合占比={fraction}，额外软目标BCE权重={kd}；真实BCE保留'
            family='真实数据蒸馏' if kd else '弱训练序列专家' if fraction else '同起点额外训练对照';control=not kd and not fraction
        elif 'data_views' in config:
            names={'full199':'相同真实目标的完整199题历史回放','history20':'同一真实目标只保留最近20题历史','history50':'同一真实目标只保留最近50题历史','related199':'最近199题内只留相关KC及紧邻历史'}
            view=spec['view_name'];description=names.get(view,view)+f"；多视图批次占比={spec['mix']}，其他批次仍用原生数据"
            if view.startswith('boundary_control_'):description='相同真实目标块，仅保留1题紧邻前缀的匹配回放对照'+f"；视图批次占比={spec['mix']}"
            elif view.startswith('boundary_'):description='原200题切片目标按最多'+view.split('_')[-1]+'题拆块并补真实前缀'+f"；视图批次占比={spec['mix']}"
            elif view=='real_weak_templates':description='训练内部OOF弱UID的相同题目/时间模板，保留真实答案回放'+f"；视图批次占比={spec['mix']}"
            elif view.startswith('simulator_p'):description='训练题目难度＋训练学生水平的因果统计模拟，持久性='+str(int(view.split('p')[-1])/100)+f"；合成视图批次占比={spec['mix']}"
            if spec.get('view_schedule'):
                schedule=spec['view_schedule'];description=('相关历史→加回一半干扰→完整历史，每阶段'+str(schedule['horizon'])+'轮' if schedule['mode']=='progressive' else '相关/半干扰/完整三类同目标历史固定轮转混合对照')+f"；视图批次占比={spec['mix']}"
            family='真实历史多视图匹配对照' if spec.get('is_control') else '真实历史多视图'
            # These controls actively change the data. They are reported as
            # augmentation controls, never mistaken for exact B0 reproduction.
            control=bool(spec.get('is_control'))
        else:
            recipe=spec.get('recipe','native');description=LABELS.get(recipe,recipe)+f"，抽样强度={spec.get('strength',0)}";family=LABELS.get(recipe,recipe);control=recipe in ['native','uniform']
        entry=add(tid,out,json.loads(p.read_text()),description,family,control);entry['evidence_files'].append(str((out/'balance.json').resolve()))
    notes=[]
    for name,family in design['families'].items():
        p=root/'families'/name/'state.json';s=json.loads(p.read_text()) if p.exists() else dict(status='queued',rounds=[])
        notes.append(f"{name}：{s['status']}，已完成{len(s.get('rounds',[]))}轮。")
    p=root/'expert_phase/state.json';s=json.loads(p.read_text()) if p.exists() else dict(status='queued',phase='等待四份训练内部OOF')
    notes.append(f"专家/蒸馏阶段：{s['status']}；{s.get('phase','')}。OOF只用于训练弱UID识别，蒸馏软目标为因果训练片段预测，并非OOF软目标。")
    for name in ['WB','WS20','WS50','WR','WP','GS']:
        p=root/'window_campaign'/name/'state.json'
        if p.exists():
            s=json.loads(p.read_text());notes.append(f"{name}历史/生成数据阶段：{s['status']}，已完成{len(s.get('rounds',[]))}轮。")
    notes+=['全集目录中的窗口多视图/渐进切换/模拟数据等若尚无结果，只表示待实施或条件未满足，不能计为完成。',
        '初步候选同时要求通过B0保护与匹配均匀重采样/额外训练对照；本工具数值门槛与控制资格合并。OOF模型不参与fold0正式比较。']
    if (root/'queue_recovery01.json').exists():notes.append('WP/GS首次接续在训练前失败，已保留日志并登记替代启动job19/20；失败启动不计完整训练，未停止任何已运行科学训练。最新状态以执行总账05为准。')
    manifest=dict(title='QIKT双GRU训练数据研究：固定弱20%结果与序列分析',candidate_rule='weak20',scope=dict(dataset='nips_task34',fold=0,split='development',evaluation_unit='question',context='最多199个历史题目＋当前目标；原生QIKT多KC共同编码',target_keys=['orirow','qidx'],min_targets=20,min_minority=5,ddof=0),
        raw_sequences=str((data/base_config['data_config']['train_valid_original_file_quelevel']).resolve()),train_folds=[1,2,3,4],eval_folds=[0],trials=trials,
        sections=[dict(title='原B0及全部已完成数据实验',baseline='B0',trials=[t['id'] for t in trials],comparisons=comparisons)],
        analysis=dict(bootstrap=500,bootstrap_seed=42,rare_quantile=.25,feature_quantile=.75,min_group_n=30,top_k=5,bottom_k=3),
        method_notes=['目标为固定B0最弱20%与自身最弱20%均值提高，不自动改变原生验证AUC选模和早停。原B0主N773、弱20%=155；正式windowauclate_mean缺失。',
            'D0为重现对照、S0为同预算随机重采样对照、E0为同起点额外训练对照，它们不登记成优化候选。',
            '训练数据选择不用fold0弱序列UID；各窗口状态特征只使用该窗口首个上下文题及其之前历史。首片段历史不足时回到普通权重，不声称已专门增强早期冷启动。',
            '每epoch训练片段抽样次数固定，实际有效目标数因片段长度不同而变化；保留每epoch抽样哈希和有效目标曝光统计，不称完全相同token预算。'],status_notes=notes)
    path=root/'data_report_manifest.json';atomic_json(path,manifest);return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();manifest=prepare(root)
    repo=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(repo/'skills/sequence-fairness-report/scripts/build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'full_report_analysis'),'--report',str(repo/'docs/QIKT_GRU_弱20训练数据研究/02_结果汇总.md')],check=True)


if __name__=='__main__':main()
