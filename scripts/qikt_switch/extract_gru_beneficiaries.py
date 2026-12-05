"""Extract beneficiary tables from the published Markdown, without inference.

The detailed tables are copied verbatim. The index uses their displayed
precision and records the source digest, so it is an excerpt, not a new audit.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
from pathlib import Path
import re


FAMILIES = [
    ('S1_low_state','薄弱历史增采样','增加窗口开始前低正确率历史的抽样机会'),
    ('N4_uid_balance','原始序列均衡','按UID片段数修正训练抽样权重'),
    ('C1_curriculum','混合课程','从容易历史逐步转向混合困难历史'),
    ('S2_turn','转折历史增采样','增加真实正误转折历史片段的抽样机会'),
    ('E1_expert','弱序列专家','从B0微调，集中抽取训练内部OOF确定的弱UID'),
    ('WB','切片边界补历史','将目标拆块并补充真实前缀'),
    ('WS20','20题短历史','同一真实目标只保留最近20题历史'),
    ('WS50','50题历史','同一真实目标只保留最近50题历史'),
    ('WR','相关KC历史','保留最近199题内相关KC历史与紧邻前题'),
    ('WP','渐进历史','相关历史→半数其他历史→完整历史'),
    ('GS','统计模拟学生','混入训练统计生成的模拟反应，与真实模板回放比较'),
    ('N5_rare','低频题覆盖','仅依据训练题频次温和增加低频覆盖'),
]


def cells(line):
    return [value.strip() for value in line.strip().strip('|').split('|')]


def number(value):
    found=re.search(r'[+-]?\d+(?:\.\d+)?',value.replace('**','').split('<br>')[0])
    if not found:raise ValueError('No displayed number: '+value)
    return float(found.group())


def family(tid):
    return tid.rsplit('_r',1)[0]


def is_control(tid):
    return '_control' in tid or tid.startswith(('D0_','S0_','E0_'))


def subgroup_summary(item,positive):
    # Exclude the full cohort and overlapping baseline tail bins when looking
    # for descriptive sequence traits. Retain the support threshold from the
    # original report; do not turn the least negative group into a beneficiary.
    groups=[row for name,row in item['groups'].items() if name!='全部主序列' and not name.startswith('固定baseline') and number(row[1])>=30]
    groups=[row for row in groups if number(row[4])>0] if positive else [row for row in groups if number(row[4])<0]
    if not groups:return '无正平均增益特征组' if positive else '无负平均增益特征组'
    row=(max if positive else min)(groups,key=lambda row:number(row[4]))
    return f'{row[0]}<br>N={row[1]}，Δ={number(row[4]):+.6f}'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    raw=args.source.read_bytes();text=raw.decode();source_hash=hashlib.sha256(raw).hexdigest()
    start=text.index('## 3. 哪些序列受益、哪些序列受损');end=text.index('\n## ',start+1);section=text[start:end]
    pieces=re.split(r'^### ',section,flags=re.M);intro=pieces[0].split('\n',1)[1].strip();items=[]
    config_rows={}
    table_section=text[text.index('## 1. 全部实验'):text.index('## 2. ')]
    for line in table_section.splitlines():
        if line.startswith('| '):
            row=cells(line)
            if len(row)==12 and row[0] not in ['配置','---']:config_rows[row[0]]=row
    for piece in pieces[1:]:
        heading,body=piece.split('\n',1);tid=heading.rsplit('：',1)[-1].strip()
        if tid not in config_rows:raise ValueError('Comparison missing experiment metadata: '+tid)
        # Keep group and real-UID examples; endpoints and variance identities
        # remain in the full report and are outside this requested excerpt.
        detail=body.split('极差端点及固定基线端点的变化',1)[0].strip()
        if '| 序列群体 |' not in detail or '| 类型 | UID |' not in detail:raise ValueError('Required source tables missing')
        groups={}
        for line in detail.split('| 类型 | UID |',1)[0].splitlines():
            if line.startswith('| '):
                row=cells(line)
                if len(row)==9 and row[0] not in ['序列群体','---']:groups[row[0]]=row
        if '固定baseline弱20%' not in groups or '全部主序列' not in groups:raise ValueError('Tail/full group missing')
        for row in groups.values():
            counts=[int(v) for v in row[7].split('/')]
            if len(counts)!=3 or sum(counts)!=int(number(row[1])):raise ValueError('Subgroup count inconsistency')
        items.append(dict(id=tid,heading=heading,detail=detail,groups=groups,config=config_rows[tid]))
    if len({item['id'] for item in items})!=len(items):raise ValueError('Duplicate source comparison')
    controls=[item for item in items if is_control(item['id'])];optimized=[item for item in items if not is_control(item['id'])]
    grouped=defaultdict(list)
    for item in optimized:grouped[family(item['id'])].append(item)
    unknown=set(grouped)-{entry[0] for entry in FAMILIES}
    if unknown:raise ValueError('Add a Chinese explanation before publishing unknown directions: '+str(unknown))
    stamp=datetime.now().astimezone().isoformat(timespec='seconds');baseline=config_rows['B0']
    lines=['# 数据方向：哪些序列受益、哪些序列退化','',
        f'提取时间：{stamp}。来源：[完整结果报告]({args.source.name})第3节“哪些序列受益、哪些序列受损”；本文件是阅读摘录，**未重新训练、未重新推理、未重新计算AUC**。',
        '',f'覆盖{len(items)}项对B0比较：{len(optimized)}个优化配置、{len(controls)}个对照配置，全部保留。先看下方总览，再按方向展开；各详细表与原报告逐字一致，数值精度、加粗和箭头原样保留。',
        '', '## 先统一理解这几列','',
        '- 全部比较都是“当前配置减原始B0”，不是减该方向的匹配回放对照；局部受益不等于通过匹配对照或整个方案有效。',
        '- 固定弱20%：按原B0排序固定的155条序列；“提升/下降/持平”按该行群体内的序列逐条计数。',
        '- 特征组：例如短序列、低正确率、高切换、低频题、相关历史。组之间重叠，人数不能相加；某组平均提升也不表示组内每条序列都提升。',
        '- 具体UID示例来自每个配置实际提升最多的5条、退化最多的3条，是事后极端案例，不是代表性样本，也不能拿去作训练标签。',
        '- 这里的AUC来自现有开发验证窗口预测，**不是已经对齐标准链路的正式`windowauclate_mean`**；不能据此证明该主指标已保持。高切换指答案正误切换，不是知识点切换。',
        '- 标准差/极差后↑表示缩小，↓表示扩大；加粗只是对应表中的点值最优，不能当作推荐。',
        '', '数据集nips_task34，题目/KC双独立GRU，fold0开发集、seed42。主子集773条（目标≥20、较少类别≥5），ddof=0。B0完成27个epoch、选中17；其他配置的完成/选中epoch放在各自展开表前。',
        '', '| 原始对照 | 全部主序列N | 序列宏AUC | 固定弱20% N | 固定弱20%平均AUC | 固定强25% N | 固定强25%平均AUC | 标准差 | 极差 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        f'| B0原始双GRU | {baseline[5]} | {baseline[7]} | 155 | 0.595299 | 194 | 0.823196 | {baseline[8]} | {baseline[9]} |',
        '', '## 一眼看各方向：哪些序列获益','',
        '下面每个方向只取“固定B0弱20%平均增益最大”的一轮作导航，**不是新增推荐，也不表示另外两轮有效**。所有轮次仍在后面完整保留。特征组只从原报告N≥30且平均Δ>0的组中挑最大值；没有正增益就明确写没有。总览来自原表显示精度，不作新显著性检验。',
        '', '| 方向：做了什么 | 导航轮次 | 弱20%：B0→当前；绝对Δ | 弱20%提升/下降/持平 | 全部773条提升/下降/持平 | 哪类特征序列平均受益最多 | 哪类特征序列平均受损最多 |',
        '|---|---|---|---|---|---|---|']
    for key,label,description in FAMILIES:
        if key not in grouped:continue
        item=max(grouped[key],key=lambda item:number(item['groups']['固定baseline弱20%'][4]));weak=item['groups']['固定baseline弱20%'];all_group=item['groups']['全部主序列']
        lines.append(f'| {label}：{description} | {item["id"]} | {weak[2]} → {weak[3]}<br>Δ={number(weak[4]):+.6f} | {weak[7]} | {all_group[7]} | {subgroup_summary(item,True)} | {subgroup_summary(item,False)} |')
    lines+=['','## 全部优化轮次：先看弱组和整体受益人数','',
        '| 配置 | 弱20%平均AUC：B0→当前 | 弱20%绝对Δ | 弱20%提升/下降/持平 | 全部773条提升/下降/持平 | 固定强25%平均Δ |',
        '|---|---|---:|---|---|---:|']
    for key,_,_ in FAMILIES:
        for item in grouped.get(key,[]):
            weak=item['groups']['固定baseline弱20%'];full=item['groups']['全部主序列'];strong=item['groups']['固定baseline强25%']
            lines.append(f'| {item["id"]} | {weak[2]} → {weak[3]} | {number(weak[4]):+.6f} | {weak[7]} | {full[7]} | {number(strong[4]):+.6f} |')
    lines+=['','## 按方向展开：全部群体表与具体UID','',
        '点开所需配置即可。每项保留原来的15类群体、两侧AUC、变化幅度、标准差/极差、受益/退化人数，以及原来的真实UID示例；不会只摘正向案例。','']
    def details(item):
        cfg=item['config'];return ['<details>',f'<summary>{item["id"]}：{cfg[1]}</summary>','',
            f'**训练元信息：** nips_task34 / fold0 / seed={cfg[3]}，完成/选中epoch={cfg[4]}；主子集N={cfg[5]}。',
            '',item['detail'],'','</details>','']
    for key,label,description in FAMILIES:
        if key not in grouped:continue
        lines += ['### '+label,'',description+'。该方向'+str(len(grouped[key]))+'轮全部保留。','']
        for item in grouped[key]:lines+=details(item)
    lines+=['## 对照配置：避免把包装波动误认作机制收益','',
        '这些配置不登记为优化候选，但其受益/退化表同样保留。下表及展开内容仍是“对照配置减B0”；它们不是候选减匹配对照。','',
        '| 对照配置 | 做了什么 | 弱20%平均AUC：B0→当前 | 弱20%绝对Δ | 弱20%提升/下降/持平 | 全部773条提升/下降/持平 |',
        '|---|---|---|---:|---|---|']
    for item in controls:
        weak=item['groups']['固定baseline弱20%'];full=item['groups']['全部主序列'];lines.append(f'| {item["id"]} | {item["config"][1]} | {weak[2]} → {weak[3]} | {number(weak[4]):+.6f} | {weak[7]} | {full[7]} |')
    lines+=['']
    for item in controls:lines+=details(item)
    lines+=['## 分组定义及来源','',intro,'', '## 摘录核验','',
        f'- 来源文件：`{args.source.name}`；SHA256：`{source_hash}`。',
        f'- 原报告受益章节{len(items)}项比较，本摘录保留{len(items)}项；{len(optimized)}个优化配置和{len(controls)}个对照分别展示。',
        '- 原有分组表与UID示例按原文复制；弱组/全部群体的提升、下降、持平计数均核对与群体N一致。总览与索引只复用原表显示值，未读取预测重新计算。',
        '- 原报告的极差端点、方差分解、不确定性完整表和总体指标表留在原文件；本摘录只聚焦“哪些序列受益/受损”。',
        '- 报告仅为事后描述。多个配置、多个重叠群体同时查看会放大偶然发现，不能据此单独断言因果或稳定收益。','']
    output='\n'.join(lines)
    # Verify all requested detailed tables survived unchanged exactly once.
    for item in items:
        if output.count(item['detail'])!=1:raise ValueError('Detailed excerpt altered, duplicated or omitted: '+item['id'])
    args.output.parent.mkdir(parents=True,exist_ok=True);temporary=args.output.with_suffix('.tmp');temporary.write_text(output);temporary.replace(args.output)
    print(dict(output=str(args.output),comparisons=len(items),optimization_configs=len(optimized),controls=len(controls),source_sha256=source_hash,bytes=len(output.encode())))


if __name__=='__main__':main()
