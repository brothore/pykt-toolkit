"""C24 export all model/epoch pairs with matched randomization audit."""
import csv,shutil,zipfile
from kt_audit import report,unpack,ids
from kt_bridge import *
from kt_material import ARMS,ALL
import numpy as np

FULL=['process',*ALL]
SMALL=[*ARMS,'sham']
TAGS=FULL+SMALL
TITLES=dict(zip(FULL+SMALL,['认知操作指令','旧通用指令','认知负荷','重排选项','误区指令','三视角平均','整题与三视角','整题与题干','指令差分',
 'C19 A 给答案','C19 B 盲答','C19 C 证据','C20 独立解题','C20 技能','C21 正序','C21 反序','C22 前驱','C22 形态','C23 主次技能','练习与误区','C21 错配']))
A='windowauclate_mean'
def matrix():
    path=C/f'metrics-42-{len(TAGS)}.csv'
    rows=list(csv.DictReader(path.open()))
    by={(r['model'],r['tag']):r for r in rows}
    assert len(by)==len(rows)==len(NAMES)*(1+len(TAGS))
    text=[]
    add=text.append
    add('## 跨骨干结果\n')
    add('三年级 jiuzhang_grade3，开发 fold 0，seed 42。每格为 windowauclate_mean 增量及训练轮数/最佳轮数。首行为基线绝对值。五骨干均值只作描述。')
    for title,tags in [('全题库 C18',FULL),('小样本替换',SMALL)]:
        add('\n### '+title+'\n')
        add('|方案|改动题/直接目标/含历史目标|AKT|DKT|SAKT|SimpleKT|DKVMN|均值|')
        add('|---|---|---:|---:|---:|---:|---:|---:|')
        for t in ['plain-all']+tags:
            ref=t=='plain-all'
            z=[by[n,t] for n in NAMES]
            vals=[float(r[A if ref else 'delta_'+A]) for r in z]
            k=z[0]
            assert all(r['direct']==k['direct'] and r['prefix']==k['prefix'] for r in z)
            cells=[f"{v:+.6f} ({r['epochs']}/{r['best']})" for v,r in zip(vals,z)]
            add('|'+TITLES.get(t,'整题基线')+f"|{k['changed']}/{k['direct']}/{k['prefix']}|"+'|'.join(cells)+f'|{np.mean(vals):+.6f}|')
    add('\n## 联合指标与退化\n')
    add('所有实验均在窗口逐题按 Python round4 计分。整体含 327 名学生、5,063 个目标。个人 AUC 基于 219 名两类齐全的学生，总体标准差 ddof=0。另 108 人的 491 个目标仅进入整体。极差为原始最大值减最小值。Δ 对照相同模型、相同 seed 的原整题表。学生平均、标准差、极差与整体四项绝对值、变化、端点、退化人数、个人弱组诊断、首五次 AUC 和早停轮次见 metrics.csv。')
    for t in ['plain-all',*TAGS]:
        z=[by[m,t] for m in NAMES]
        print(t,'avg %.6f'%np.mean([float(r['delta_'+A]) for r in z]),'wins',sum(float(r['delta_'+A])>0 for r in z),
              'macro wins',sum(float(r['delta_macro'])>0 for r in z),'passes',sum(r['passes']=='True' for r in z))
    print('CI',[(r['model'],r['tag'],r['ci_low'],r['ci_high']) for r in rows if float(r['ci_low'])>0 or float(r['ci_high'])<0])
    print('steps',sum(int(r['steps']) for r in rows))
    if any(r['passes']=='True' for r in rows): raise RuntimeError('joint candidate needs review')
    add('\n没有方案同时满足整体和个人均值不降、标准差与极差均下降的要求。每个区间是对同一批学生做 2,000 次配对 bootstrap，条件为已训练的模型，未校正多次尝试。不要把单个正增量当作稳定获益。')
    (C/'matrix.md').write_text('\n'.join(text))
    shutil.copyfile(path,C/'metrics.csv')

def control():
    rec=ids(); rows=[]
    d=C/'runs/42/dkt'
    assert read(d/'repeat/validation_window/predictions.json')==read(d/'plain-all/validation_window/predictions.json')
    for seed in [42,7,2026]:
        for tag in ['plain-all','forward','sham']:
            p=C/'runs'/str(seed)/'dkt'/tag
            a,_,_=unpack(p,rec)
            assert a['config']['seed']==seed and Path(a['config']['semantic'])==folder(tag)
            rows.append(dict(seed=seed,arm=tag,**{k:a[k] for k in ['epochs','best_epoch',A,'macro','std','span','targets','two_class']}))
    with (C/'controls.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for t in ['plain-all','forward','sham']:
        print('DKT',t,[v[A] for v in rows if v['arm']==t])
if __name__=='__main__':
    if 'refresh' in sys.argv: report(TAGS)
    matrix();control()
