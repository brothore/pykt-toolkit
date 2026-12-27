"""Deterministic Chinese report; presentation never changes candidate criteria."""
import json
import os
from pathlib import Path
from .inputs import sha256

GROUP_NAMES={
    'all':'全部主序列', 'fixed_baseline_weak10':'固定基线最弱10%',
    'fixed_baseline_weak20':'固定基线最弱20%', 'fixed_baseline_weak25':'固定基线最弱25%',
    'fixed_baseline_strong25':'固定基线最强25%', 'short_lt100':'短序列：目标数<100',
    'long_ge400':'长序列：目标数≥400','low_correctness_posthoc_lt0.4':'低正确率<0.4（事后）',
    'high_switch_posthoc_ge0.5':'高切换率≥0.5（事后）',
    'rare_question_fraction_gt_train_q75':'低频题覆盖比例>训练Q75',
    'mean_log_gap_ge_train_q75':'平均log2(分钟间隔+1)≥训练Q75',
    'large_gap_fraction_gt_train_q75':'长中断比例>训练Q75',
    'mean_prefix_kc_support_ge_train_q75':'相关历史覆盖≥训练Q75',
    'distinct_kcs_ge_train_q75':'知识点种类≥训练Q75',
    'multikc_fraction_ge_train_q75':'多知识点题比例≥训练Q75'}


def group_name(name,thresholds):
    label=GROUP_NAMES.get(name,name)
    if label=='时间间隔≥训练Q75':label='平均log2(分钟间隔+1)≥训练Q75'
    return label.replace('Q75','Q'+f"{100*thresholds.get('feature_quantile',.75):g}")


def number(value,precision=9):
    return '缺失' if value is None else f'{value:.{precision}f}'


def signed(value):return '缺失' if value is None else f'{value:+.6f}'


def percent(base,current,lower=False):
    if base is None or current is None:return '缺失'
    if base==0:return '不适用（基线为0）'
    delta=(current/base-1)*100
    if lower:return ('↑' if delta<0 else '↓' if delta>0 else '→')+f'{abs(delta):.3f}%'
    return f'{delta:+.3f}%'


def table(headers,rows):
    escape=lambda x:str(x).replace('|','\\|').replace('\n','<br>')
    return '\n'.join(['| '+' | '.join(map(escape,headers))+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(map(escape,row))+' |' for row in rows]])+'\n'


def pair_values(b,c,lower=False):
    if b is None or c is None:return '缺失'
    best=min(b,c) if lower else max(b,c)
    mark=lambda v:'**'+number(v,6)+'**' if v==best else number(v,6)
    return mark(b)+' → '+mark(c)+'<br>'+percent(b,c,lower)


def interval(pair,key):
    value=pair['balance']['ci95'].get(key)
    if not value:return '未计算'
    return '['+', '.join(signed(x) for x in value)+']'


def render(analysis,report_path,review_notes=None):
    m=analysis['manifest'];trials=analysis['trials'];pairs=analysis['comparisons'];scope=m['scope']
    metric_splits={t['formal'].get('split') for t in trials.values() if t['formal'].get('windowauclate_mean') is not None}
    development_metric=metric_splits=={'development'}
    metric_header='开发windowauclate_mean' if development_metric else 'windowauclate_mean（划分分别注明）' if 'development' in metric_splits else '正式windowauclate_mean'
    passed=[p for p in pairs.values() if p['balance']['exploratory_candidate_pass']]
    summary=f"已纳入 **{len(trials)} 个完整评估配置、{len(pairs)} 项匹配比较**；{len(passed)}项通过本批初步点候选条件。完成训练或队列跑完不等于实现稳定的公平性改善。"
    if passed:
        summary+=' 点候选：'+ '、'.join(trials[p['comparison']['candidate']]['spec']['family']+'（`'+p['comparison']['candidate']+'`）' for p in passed)+'。'
        for p in passed:
            b=p['balance'];summary+=f" 标准差{percent(b['baseline']['std_ddof0'],b['candidate']['std_ddof0'],True)}，极差{percent(b['baseline']['range'],b['candidate']['range'],True)}；仍有{b['worsened']}/{b['N']}条序列退化，不能解释为逐条改善。"
    intro=[f"数据集 **{scope['dataset']}**，fold **{scope['fold']}**，评估划分 **{scope['split']}**；计分单位 **{scope['evaluation_unit']}**。上下文：{scope['context']}。各行seed、实际训练epoch与选中epoch均在表内。",
        f"主子集：每条orirow目标数≥{scope['min_targets']}、较少类别数≥{scope['min_minority']}；标准差 **ddof=0**。单类别序列保留计数，序列AUC记未定义，不填0.5、不纳入宏AUC。pooled AUC使用当前评估全部目标，序列平均/标准差/极差使用主子集，二者统计范围不同。",
        '**指标方向：** AUC、序列均值使用带正负号的相对百分比；标准差和极差缩减写作↑，扩大写作↓。绝对ΔAUC是0–1尺度上的差值。加粗表示对应表或同一群体内的点值最优，不等于联合推荐；性能明显下降时，即使标准差最低也不视为成功。',
        '**正式指标：** `windowauclate_mean` 只从每个配置提供的 `all_results.json` 同名字段读取。缺失时标缺失，不以本报告pooled AUC、window_testauc或其他字段代替。正式字段如存在也不与开发pooled混算变化。',
        '**初步点候选：** 标准差、极差都下降，pooled、序列平均、自身最弱10%、基线固定最弱10%与最强25%群体均值均不下降；逐序列无退化另列。有限验证样本与单seed不提供未来数据不退化保证。',
        f"**解释边界：** 训练/验证划分决定分组阈值；完整标签正确率、切换率、基线弱强分组和极端UID是披露的事后诊断，不作为训练权重或路由标签。群体可重叠，不能相加；N<{m.get('analysis',{}).get('min_group_n',30)}仅作线索，不进行跨群体显著性排名。尾部人数按比例向上取整，AUC并列按UID稳定排序；提升/退化计数使用1e-12数值容忍，标准差/极差下降也须超过该数值噪声水平。"]
    if (scope['min_targets'],scope['min_minority']) == (2,1):
        intro=[x for x in intro if not x.startswith('**初步点候选：**')]
        intro+=['**初步点候选：** 全部双类别学生等权。逐题总体 AUC 和学生平均 AUC 均不降，标准差和原始极差均下降。弱强组仅作诊断。原生字段缺失时只能称复算候选。']
    intro+=m.get('method_notes',[])
    if development_metric:
        intro=[x for x in intro if not x.startswith('**正式指标：**')]
        intro+=['**开发窗口主指标：** 本表`windowauclate_mean`从各项`all_results.json`同名字段读取，文件明确标记split=development；它是开发验证结果，不能称为正式测试结果。字段名相同不代表划分相同，也不从其他AUC字段回填。']
    if m.get('candidate_rule','dispersion')=='weak20':
        intro=[x for x in intro if not x.startswith('**初步点候选：**')]
        intro+=['**本批弱20%初步候选：** 固定基线弱20%和自身弱20%均提高，pooled/宏平均/固定强25%不降，标准差和极差不同时恶化；如声明匹配训练对照资格，还必须同时通过该门槛。该目标与要求标准差/极差同时下降的旧均衡协议不同。']
    coverage=[]
    for tid,t in trials.items():
        v=t['metrics'];coverage.append([tid,v['events'],v['total_sequences'],v['two_class_sequences'],v['single_class_sequences'],v.get('single_class_events','—'),number(v.get('single_class_brier'),6),v['primary_n']])
    intro+=['覆盖核验：\n\n'+table(['配置','计分目标数','全部序列数','两类序列数','单类序列数','单类目标数','单类 Brier','主子集N'],coverage)]
    missing_semantics={k for p in pairs.values() for k in p['alignment']['semantic_columns_unavailable']}
    if missing_semantics:intro+=['**身份核验限制：** 比较输入双方均缺少 '+ '、'.join(sorted(missing_semantics))+' 列，因此没有核验这些题目/KC语义身份；只核验了已提供的完整目标键和标签，不能声称全部语义身份已通过。']
    unknown_formal=[tid for tid,t in trials.items() if t['formal'].get('metadata_unavailable')]
    if unknown_formal:intro+=['**正式结果元数据限制：** '+ '、'.join(unknown_formal)+' 的正式JSON缺少部分model/dataset/fold/seed身份字段；数值仅按提供文件读取，身份未完全独立核验。']
    overall=[]
    for section in m['sections']:
        ids=section['trials'];base=trials[section['baseline']]['metrics']
        keys=['pooled_auc','macro_auc','std_ddof0','range']
        best={k:(min if k in ['std_ddof0','range'] else max)(trials[i]['metrics'][k] for i in ids) for k in keys}
        rows=[]
        for tid in ids:
            t=trials[tid];spec=t['spec'];v=t['metrics'];cells=[]
            for k in keys:
                x=number(v[k]);cells.append('**'+x+'**' if v[k]==best[k] else x)
            delta='基线' if tid==section['baseline'] else '<br>'.join(f'{label} '+percent(base[k],v[k],k in ['std_ddof0','range']) for k,label in [('pooled_auc','pooled'),('macro_auc','平均'),('std_ddof0','标准差'),('range','极差')])
            epoch_text='/'.join('缺失' if spec[k] is None else str(spec[k]) for k in ['epochs','selected_epoch'])
            rows.append([tid,spec['description'],spec.get('scale','—'),spec['seed'] if spec['seed'] is not None else '缺失',epoch_text,v['primary_n'],*cells,delta,number(t['formal']['windowauclate_mean'])])
        section_scope={**scope,**trials[section['baseline']]['spec'].get('scope',{})}
        overall+=['### '+section['title'],'',f"本表固定对照：`{section['baseline']}`。每一行都是一个完整配置，不拼接不同轮次的最优指标。计分单位={section_scope['evaluation_unit']}，划分={section_scope['split']}，上下文={section_scope['context']}。",'',
            table(['配置','改了什么','scale','seed','实际/选中epoch','主N','pooled AUC ↑','序列平均 ↑','标准差 ↓','极差 ↓','相对本表baseline',metric_header],rows),'']
    protection=[]
    for section in m['sections']:
        base=trials[section['baseline']]['metrics']
        rows=[[section['baseline'],'本表固定baseline',number(base['own_bottom10_mean'],6),number(base['own_bottom20_mean'],6),
            '+0.000000','+0.000000','+0.000000',f"0/0/{base['primary_n']}",'0/0/0','+0.000000','参考对照','参考对照']]
        for comp in section['comparisons']:
            p=pairs[comp['id']];b=p['balance'];d=b['deltas'];c=b['candidate'];decl=b['decline_counts']
            failed=[k for k,v in b['checks'].items() if not v]
            labels={'std_reduced':'标准差未降','range_reduced':'极差未降','macro_preserved':'序列均值下降','fixed_weak_preserved':'固定弱组下降','own_tail_preserved':'自身尾部下降','strong_preserved':'固定强组下降','pooled_preserved':'pooled下降'}
            labels.update(fixed_weak20_improved='固定弱20%未提高',own_tail20_improved='自身弱20%未提高',dispersion_not_both_worse='标准差与极差同时恶化',matched_control_passed='未通过匹配对照或属于对照配置')
            flag='初步点通过' if not failed else '；'.join(labels.get(k,k) for k in failed)
            rows.append([comp['id'],f"{comp['candidate']} − {comp['baseline']}",number(c['own_bottom10_mean'],6),number(c['own_bottom20_mean'],6),
                signed(d['fixed_baseline_bottom10_mean']),signed(d['fixed_baseline_bottom20_mean']),signed(d['fixed_baseline_top25_mean']),
                f"{b['improved']}/{b['worsened']}/{b['tied']}",f"{decl['0.001']}/{decl['0.005']}/{decl['0.01']}",signed(b['worst_delta']),flag,'是' if b['strict_goal_pass'] else '否'])
        protection+=['### '+section['title'],'',table(['比较ID','变化方向','自身最弱10%均值','自身最弱20%均值','固定弱10% Δ','固定弱20% Δ','固定强25% Δ','提升/下降/持平','下降>0.001/0.005/0.01','最差Δ','点候选判定','逐条保护也通过'],rows),'']
    cirows=[]
    for cid,p in pairs.items():cirows.append([cid,interval(p,'std_delta'),interval(p,'macro_delta'),interval(p,'fixed_bottom10_delta'),interval(p,'fixed_bottom20_delta'),interval(p,'own_bottom20_delta'),interval(p,'fixed_top25_delta')])
    protection+=['### 配对不确定性','',f"同一orirow成对重采样，次数{m.get('analysis',{}).get('bootstrap',500)}，seed={m.get('analysis',{}).get('bootstrap_seed',42)}；固定弱/强组成员不随重采样重新排序，自身尾部在每次重采样中重新排序。区间跨0表示方向仍不确定。多轮参数筛选未作确认性多重比较校正；这些区间不能证明跨seed稳定。",'',table(['比较ID','标准差Δ 95%区间','序列平均Δ 95%区间','固定弱10%Δ 95%区间','固定弱20%Δ 95%区间','自身弱20%Δ 95%区间','固定强25%Δ 95%区间'],cirows),'']
    thresholds=analysis['thresholds'];thresholdrows=[]
    feature_names={'rare_question_fraction':'低频题覆盖比例','mean_log_gap':'平均log2分钟间隔','large_gap_fraction':'长中断比例（间隔≥60分钟）','mean_prefix_kc_support':'平均相关历史次数','distinct_kcs':'知识点种类数','multikc_fraction':'多知识点题比例'}
    for k,label in feature_names.items():thresholdrows.append([label,number(thresholds.get(k),6),f"训练序列Q{100*thresholds.get('feature_quantile',.75):g}"])
    profiles=['阈值、尾部归属均固定于本项对照；不同比较的弱组成员可能不同。正确率/切换率与极端UID只用于解释，不用于训练或挑选测试专家。分组为空仍报告N=0。','',
        f"训练序列数={thresholds['train_sequences']}，验证序列数={analysis.get('feature_coverage',{}).get('evaluation_sequences',next(iter(trials.values()))['metrics']['total_sequences'])}；低频题定义：训练出现次数≤{number(thresholds['rare_cutoff'],3)}（训练题频次Q{100*thresholds.get('rare_quantile',.25):g}），训练未见题频次按0处理。时间戳缺失的群体不填造时间特征。",'',table(['特征','分组阈值','来源'],thresholdrows),'']
    for cid,p in pairs.items():
        comp=p['comparison'];b=p['balance'];d=b['deltas'];variance=b['variance'];rows=[]
        kinds={'matched_retraining':'匹配重训比较','fixed_weight_intervention':'固定权重推理干预，不是删除后重训','fusion':'模块融合比较'}
        kind=kinds.get(comp.get('evidence_kind'),comp.get('evidence_kind','未声明，不能推断为重训消融'))
        profiles+=['### '+comp.get('label',cid),'',f"比较方向：**{comp['candidate']} − {comp['baseline']}**。证据类型：{kind}。{comp.get('description','')} 主子集N={b['N']}。",'']
        for g in p['groups']:
            label=group_name(g['name'],thresholds)
            if not g['N']:rows.append([label,0,'—','—','—','—','—','—','空组']);continue
            rows.append([label,g['N'],number(g['baseline_mean'],6),number(g['candidate_mean'],6),signed(g['delta_mean'])+'<br>'+percent(g['baseline_mean'],g['candidate_mean']),
                pair_values(g['baseline_std'],g['candidate_std'],True),pair_values(g['baseline_range'],g['candidate_range'],True),f"{g['improved']}/{g['declined']}/{g['tied']}",'小样本线索' if g['small'] else '描述性分组'])
            if g['candidate_mean']>=g['baseline_mean']:rows[-1][3]='**'+rows[-1][3]+'**'
            if g['baseline_mean']>=g['candidate_mean']:rows[-1][2]='**'+rows[-1][2]+'**'
        profiles+=[table(['序列群体','N','对照平均AUC','当前平均AUC','平均Δ与相对幅度','标准差：对照→当前','极差：对照→当前','提升/下降/持平','可靠性'],rows),'']
        eligible=[g for g in p['groups'] if g['N']>=m.get('analysis',{}).get('min_group_n',30) and g['name'] not in ['all','全部主序列','全体主序列','全部']]
        if eligible:
            high=max(eligible,key=lambda g:g['delta_mean']);low=min(eligible,key=lambda g:g['delta_mean'])
            profiles.append(f"描述性观察：上述非小样本组中，平均增益最高为「{group_name(high['name'],thresholds)}」（N={high['N']}，Δ={signed(high['delta_mean'])}）；最低为「{group_name(low['name'],thresholds)}」（N={low['N']}，Δ={signed(low['delta_mean'])}）。组间组成不同且重叠，不能据此断言模块针对该特征产生因果效果。\n")
        examples=[]
        for x in p['examples']:
            examples.append([x['type'],x['orirow'],x.get('question_targets',x['n']),x['minority'],pair_values(x['baseline_auc'],x['candidate_auc']),signed(x['delta']),
                number(x.get('rare_question_fraction'),3),number(x.get('mean_prefix_kc_support'),3),number(x.get('mean_log_gap'),3)])
        profiles+=['事后极端序列示例；只从真实正增益/负增益中分别选择，不是代表性样本，也不是可部署路由标签。', '',table(['类型','UID','题目目标数','较少类数','对照AUC → 当前AUC','ΔAUC','低频题比例','平均相关历史覆盖','平均log2分钟间隔'],examples),'']
        if b['worsened']==0:profiles+=['本比较没有实际退化序列，不列“退化最多”的正增益UID。','']
        if b['improved']==0:profiles+=['本比较没有实际提升序列，不列“提升最多”的负增益UID。','']
        endpointrows=[[x['type'],x['orirow'],number(x['baseline_auc'],6),number(x['candidate_auc'],6),signed(x['delta'])] for x in p['endpoints']]
        profiles+=['极差端点及固定基线端点的变化（并列端点全部保留）：','',table(['端点身份','UID','对照AUC','当前AUC','ΔAUC'],endpointrows),'',
            f"**分散变化的来源：** 2Cov(基线AUC,增益)={variance['covariance_twice']:+.9f}，Var(增益)={variance['gain_variance']:.9f}，相加={variance['variance_delta']:+.9f}。恒等式误差={variance['reconstruction_error']:.2e}。较弱序列增益倾向更大时协方差为负，但必须抵消增益自身的离散程度才能降低整体标准差。",'',
            f"中央90%跨度：{number(b['baseline']['q95_minus_q05'],6)} → {number(b['candidate']['q95_minus_q05'],6)}（Δ={signed(d['q95_minus_q05'])}）；去掉各模型最小/最大端点后的极差：{number(b['baseline']['range_without_min_and_max'],6)} → {number(b['candidate']['range_without_min_and_max'],6)}（Δ={signed(d['range_without_min_and_max'])}）。",'']
        if d['range']<0 and (d['q95_minus_q05']>0 or d['range_without_min_and_max']>0):profiles+=['**端点敏感性提示：极差虽然缩小，中央跨度或去端点极差却扩大，不能称为整个序列分布都收紧。**','']
    review=[]
    families={t['spec']['family'] for t in trials.values() if any(p['comparison']['candidate']==t['spec']['id'] for p in pairs.values())}
    for family in sorted(families):
        members=[p for p in pairs.values() if trials[p['comparison']['candidate']]['spec']['family']==family]
        review+=['### '+family,'',f"已有{len(members)}项完整比较；{sum(p['balance']['exploratory_candidate_pass'] for p in members)}项通过全部初步点条件。",'',m.get('mechanism_notes',{}).get(family,'当前仅有这些配置的观察，不能将组合收益归因于未做匹配消融的某个子模块。'),'']
    if review_notes:review+=['### 本批人工复核','',review_notes,'']
    status=m.get('status_notes',[])
    if not status:status=['本报告只纳入已有完整预测及元数据的配置，缺失实验不补造结果。']
    for tid,t in trials.items():
        if t['spec']['epochs'] is None or t['spec']['selected_epoch'] is None:status.append(f'{tid}：训练或选中epoch元数据缺失。')
    evidence=[f"原始输入与分析版本：`{analysis['analysis_version']}`。全部精确数值、分组、端点、UID配对及SHA256见该目录和同级 `analysis.json`；正文只做显示精度舍入。",'',
        '原始预测及数据保留在本地，不随skill或报告上传。skill代码、模板、测试可独立提交；复现时由manifest指定自己的本地输入路径。','']
    for path,sha in analysis['provenance'].items():evidence.append(f'- `{path}`：`{sha}`')
    values=dict(TITLE=m['title'],SUMMARY=summary,SCOPE='\n\n'.join(intro),OVERALL='\n'.join(overall),PROTECTION='\n'.join(protection),PROFILES='\n'.join(profiles),REVIEW='\n'.join(review),STATUS='\n\n'.join(status),EVIDENCE='\n'.join(evidence))
    template=Path(__file__).resolve().parents[2]/'assets/report-template.md'
    text=template.read_text()
    for key,value in values.items():text=text.replace('{{'+key+'}}',value)
    if any('{{'+key+'}}' in text for key in values):raise ValueError('Unresolved report template')
    path=Path(report_path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(text);os.replace(tmp,path)
    return dict(report=str(path.resolve()),report_sha256=sha256(path),template_sha256=sha256(template))
