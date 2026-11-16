"""Adapt a completed pykt AKT-style campaign to the portable manifest schema."""
import argparse
import json
from pathlib import Path
from fairness_report.inputs import atomic_json

EXPLANATIONS={
    'baseline':('原生AKT baseline','直接使用原始AKT，保留查询与历史两侧乘法Rasch；不增加迁移模块。'),
    'ukt_cov':('UKT协方差迁移','不含当前答案的题目表示查询历史交互；正对角协方差参与Wasserstein距离，alpha²聚合后以零初始化残差补充AKT。'),
    'mtkt_time':('MTKT时间迁移','将重复间隔、相邻间隔和历史次数桶，通过小型MLP作为AKT解码修正；保留原主干。'),
    'mtkt_cic':('MTKT CIC迁移','对AKT因果隐状态使用长短双因果卷积及交叉门控乘积，以零初始化残差接入。'),
    'lef_additive':('LEFOKT加性替代','保留PID、KC和响应方向参数，将查询/历史两侧乘法Rasch替换为带初始原点扣除的加性表达。')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    trials=[];raw=None;fold=None;dataset=None;states={}
    for path in sorted((root/'runs').glob('*/strict_validation/result.json')):
        r=json.loads(path.read_text());run=path.parents[1];config=json.loads((run/'config.json').read_text());cfg=config['data_config'];mode=r['mechanism']
        if not r.get('completed') or not (run/'training_complete.json').exists():raise ValueError('Incomplete run has a published result')
        if mode not in EXPLANATIONS:raise ValueError(f'Provide a Chinese explanation for unknown mechanism: {mode}')
        dpath=Path(cfg['dpath']);dpath=dpath if dpath.is_absolute() else (Path.cwd()/dpath).resolve()
        current_raw=dpath/cfg['train_valid_original_file_quelevel']
        if raw is not None and (raw!=current_raw or fold!=r['fold'] or dataset!=r['dataset']):raise ValueError('One manifest requires a single dataset/fold/raw identity')
        raw=current_raw;fold=r['fold'];dataset=r['dataset'];c=r['cohorts']['primary_20_5']
        formal=run/'all_results.json'
        trials.append(dict(id=run.name,model='akt',family=EXPLANATIONS[mode][0],description=EXPLANATIONS[mode][1],
            scale=r['scale'],seed=r['seed'],epochs=r['completed_epochs'],selected_epoch=r['selected_epoch'],predictions=str(path.parent/'window_predictions.tsv'),
            all_results_json=str(formal) if formal.exists() else None,
            evidence_files=[str(p) for p in [path,run/'config.json',run/'identity.json',run/'training_complete.json']],
            expected_metrics=dict(pooled_auc=r['validation_question_auc'],primary_n=c['N'],macro_auc=c['mean'],std_ddof0=c['std'],range=c['range'])))
    if not trials:raise ValueError('No complete evaluated trials')
    baseline=next(t['id'] for t in trials if t['family']=='原生AKT baseline')
    trials.sort(key=lambda t:(t['id']!=baseline,t['family'],int(t['id'].rsplit('_r',1)[1])))
    notes=[]
    for path in (root/'families').glob('*/state.json'):
        s=json.loads(path.read_text());states[path.parent.name]=s
        reason='找到初步点候选，后续参数暂停' if s.get('stop_reason') else '未通过时最多三轮'
        notes.append(f"{path.parent.name}：{s['status']}，完成{len(s['rounds'])}轮；{reason}。")
    missing=[t for t in ['no_rasch','no_interaction_rasch'] if not any(t in r['id'] for r in trials)]
    if missing:notes.append('本批尚未实施的删除对照：'+ '、'.join(missing)+'。原生AKT没有MTKT独立时间分支，其未加时间的对照就是baseline；不重复登记无改动训练为优化候选。')
    notes.append('本批按协议广泛筛选，初步有效后暂停；没有自动增加seed/fold/peiyou复验。正式测试未用于参数选择。')
    comparisons=[dict(id=t['id'],baseline=baseline,candidate=t['id'],label=t['family']+'：'+t['id'],description=t['description'],evidence_kind='matched_retraining') for t in trials if t['id']!=baseline]
    manifest=dict(title='AKT 三参考机制迁移：完整结果、受益序列与机制复盘',
        scope=dict(dataset=dataset,fold=fold,split='development',evaluation_unit='question',context='最多199个历史展开概念＋当前目标KC；目标各KC独立查询后均值融合，当前整题答案隔离',target_keys=['orirow','qidx'],target_policy='exclude_first',min_targets=20,min_minority=5,ddof=0),
        raw_sequences=str(raw),train_folds=[f for f in cfg['folds'] if f!=fold],eval_folds=[fold],trials=trials,
        sections=[dict(title='全部AKT baseline及模块替换轮次',baseline=baseline,trials=[t['id'] for t in trials],comparisons=comparisons)],
        analysis=dict(bootstrap=500,bootstrap_seed=42,rare_quantile=.25,feature_quantile=.75,min_group_n=30,top_k=5,bottom_k=3),
        method_notes=[
            '最优模型参数来自 best_params_20261104/akt.csv 的 nips fold0 行：d_model=64、4层、4头、d_ff=64、dropout=0.3、学习率0.001、seed3407。本批所有配置batch64；CSV没有指定batch，因此这不是对通用batch256历史训练的完全复现。',
            '沿用原生展开交互验证AUC选模：超过当前选中值0.001才更新，10轮无此提升早停，上限200；不以本报告事后均衡指标改变选模。',
            '原生概念展开训练仍有同题多KC标签关联的共同语义；严格评估隔离当前整题标签，但不据此声称训练数据接口已彻底改变。',
            '时间特征来自DateAnswered；当前事件时间可用是额外假设，不能直接证明答题前可部署。非时间方案没有输入时间特征。',
            '本批实质幅度参考：标准差缩减至少1%、极差至少2%；该分级不代替性能保护和不确定性检查。微小单seed点改善不能声称研究目标已达到。'],
        mechanism_notes={
            'UKT协方差迁移':'这是协方差距离与alpha²聚合的组合简化迁移，没有完整UKT或其对比学习目标；缺少两个子机制独立匹配消融时，不能将收益/失败归给其中某一个。源UKT证据主要为固定权重敏感性，且其Rasch同时携带题目ID。',
            'MTKT时间迁移':'时间桶解码修正提供重复练习间隔、相邻交互间隔和历史次数信息，可能补充纯内容序列模型遗漏的时间条件；本批没有逐个桶和解码位置的独立消融，不能分别归因。极差需结合端点、中央跨度及固定弱组检查。',
            'MTKT CIC迁移':'长短因果卷积提供局部历史交互组合，可能改变短期表示。若标准差/极差改善同时强组或自身尾部下降，说明当前配置存在保护权衡，不构成整体公平性成功；并非证明CIC所有接法无效。',
            'LEFOKT加性替代':'这是对AKT已有双侧乘法Rasch的重参数化替换，保留题目身份及原参数量。scale会改变新增方向的梯度尺度和表达强度。均值大幅下降而标准差变小时，应解释为整体能力退化/压强，不应当作补弱成功；确切优化成因仍需训练轨迹或匹配消融验证。'},
        status_notes=notes)
    atomic_json(a.output,manifest);print(a.output,flush=True)


if __name__=='__main__':main()
