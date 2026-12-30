"""Diagnostic label-only readout and aggregate report."""
from edu_plan_audit import *
from collections import Counter

def generate():
    real,_=samples()
    rub=read(Path('edu_graph_ref.json'))
    rows=list(csv.DictReader(open(ROOT/'summary.csv')))
    diag=list(csv.DictReader(open(ROOT/'graphs.csv')))
    names=dict(single='C21 单标签',edges='G 直接前驱',shape='H 先动作后结构',plan='J 先结构后动作')
    report=[]
    def add(s):report.append(s)
    add('## 真实题技能识别\n')
    add('|版本|合法输出|原文命中|精确率|召回率|F1|整套匹配|单技能匹配|双技能匹配|')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t,name in names.items():
        r,a,b=[i for i in rows if i['task']==t]
        add(f"|{name}|{r['valid']}/24|{r['cue']}/24|{float(r['precision']):.3f}|{float(r['recall']):.3f}|{float(r['f1']):.3f}|{r['exact']}/24|{a['exact']}/13|{b['exact']}/11|")
    add('\nC21 没有依赖结构要求，合法仅指动作描述有效。原文命中是规范化后的子串检查。13 道单技能和 11 道双技能合计 35 个参考技能。分组来自事先写好的助手评分表，不代表唯一正确解法。整套匹配要求不多报也不漏报。非法图按无标签计入召回率。\n')
    add('## 补充诊断：忽略结构有效性，仅看标签\n')
    add('|版本|报告数|命中数|微平均 F1|完全匹配|')
    add('|---|---:|---:|---:|---:|')
    for t,name in names.items():
        h=p=y=exact=0
        for q in real:
            a=load(q,t)
            _,tags,acts=parse(a,t)
            group=[s.split() for s in rub[str(q['id'])].split(';')]
            v=matches(tags,group)
            h+=v;p+=len(tags);y+=len(group);exact+=int(v==len(tags)==len(group))
        add(f'|{name}|{p}|{h}|{2*h/(p+y):.3f}|{exact}/24|')
    add('\n此项在发现非法图后补充。它保留非法图中的标签，不修改主表。\n')
    add('## 步骤依赖探针\n')
    add('|题组|版本|单步|两步串行|两步独立|独立后汇合|合计|')
    add('|---|---|---:|---:|---:|---:|---:|')
    for k,subset in [('explicit','直接表述'),('story','应用题')]:
        for t in ('edges','shape','hard','plan'):
            sel=[r for r in diag if r['task']==t and r['subset']==k]
            if not sel: continue
            c=Counter(r['expected'] for r in sel if int(r['hit']))
            add('|'+subset+'|'+names['shape' if t=='hard' else t]+'|'+'|'.join(str(c[s])+'/3' for s in TARGET.values())+f'|{sum(c.values())}/12|')
    add('\n每题需形态和步骤数同时正确。只检查图的形状，不保证动作语义、数学或标签正确。旧探针已用于诊断，C23 新增的应用题探针只比较 H 与 J。\n')
    usage=[r for t in ['single','edges','shape','hard','plan'] for r in read(ROOT/t/'rows.json')]
    assert len(usage)==len(list(ROOT.glob('*/*/*.raw')))==156
    add(f"本轮 {len(usage)} 份原始响应，{sum('output' in r for r in usage)} 份格式校验通过，生成 {sum(r['usage']['completion_tokens'] for r in usage):,} 个 token。")
    (ROOT/'tables.md').write_text('\n'.join(report))
if __name__=='__main__':generate()
