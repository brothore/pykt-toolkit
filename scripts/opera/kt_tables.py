"""Render extra-seed diagnostics and joint outcomes from audited CSVs."""
import csv
from kt_results import C,A,NAMES
def tables():
    def rows(n):
        with (C/n).open() as f:return list(csv.DictReader(f))
    out=[]
    def add(s):out.append(s)
    add('## 补充复验\n')
    add('每个骨干按同一训练种子配对。表中原整题列为绝对 AUC，其他列为相对原整题的差值，括号为训练轮数/最佳轮次。\n')
    for name,models,arms in [('全量指令',['akt','dkt'],['plain-all','clean','trap','contrast']),('小样本解释',['dkt'],['plain-all','forward','sham'])]:
        vals={(r.get('model','dkt'),int(r['seed']),r['arm']):r for r in rows('repeat.csv' if len(models)==2 else 'controls.csv')}
        add('### '+name+'\n')
        add('|骨干|种子|原整题|' + ('重排|误区指令|指令差分|' if len(models)==2 else '正序|错配|'))
        add('|---|---|'+'---:|'*len(arms))
        for m in models:
            for s in (42,7,2026):
                base=float(vals[m,s,'plain-all'][A])
                a=[]
                for k in arms:
                    v=vals[m,s,k];x=float(v[A])
                    a.append((f'{x:.6f}' if k=='plain-all' else f'{x-base:+.6f}')+f" ({v['epochs']}/{v['best_epoch']})")
                add(f'|{m.upper()}|{s}|'+'|'.join(a)+'|')
        add('')
    add('### 三种子平均差值\n')
    add('|骨干|方案 − 对照|整体 AUC|配对 95% 区间|学生平均 AUC|学生标准差|极差|')
    add('|---|---|---:|---:|---:|---:|---:|')
    for r in rows('paired.csv'):
        if r['seed']!='mean':continue
        add(f"|{r['model'].upper()}|{r['arm']} − {r['baseline']}|{float(r['delta_'+A]):+.6f}|[{float(r['ci_low']):+.6f}, {float(r['ci_high']):+.6f}]|"+'|'.join(f"{float(r['delta_'+k]):+.6f}" for k in ('macro','std','span'))+'|')
    add('\n### 全量误区指令的学生指标（seed 42）\n')
    add('括号内为对本骨干原整题的变化。\n')
    add('|骨干|整体 AUC|学生平均 AUC|学生标准差|极差|端点人数 0 / 1|改善 / 退化 / 持平|')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for r in rows('metrics.csv'):
        if r['tag']=='trap':
            add('|'+r['model']+'|'+'|'.join(f"{float(r[k]):.6f} ({float(r['delta_'+k]):+.6f})" for k in (A,'macro','std','span'))+f"|{r['zero']} / {r['one']}|{r['improved']} / {r['degraded']} / {r['same']}|")
    (C/'supplement.md').write_text('\n'.join(out))
if __name__=='__main__':tables()
