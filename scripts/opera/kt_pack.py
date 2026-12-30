"""Produce aggregate results only. Do not distribute predictions or weighted checkpoints."""
from kt_results import *
from html import escape
O=Path('/mnt/data')
def heat():
    metrics=list(csv.DictReader((C/'metrics.csv').open()))
    payload=json.dumps([dict(**r,label=TITLES.get(r['tag'],'原整题')) for r in metrics],ensure_ascii=False)
    html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OPERA · 五骨干语义对照</title>
<style>body{font:15px system-ui;color:#163848;background:#f7fafb;max-width:1100px;margin:24px auto;padding:0 12px}h1{font-size:25px}p{line-height:1.6}table{border-spacing:3px;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:right;white-space:nowrap;background:white}th:first-child{text-align:left}td small{display:block;color:#496475}select{font:inherit;padding:5px}#tab{overflow:auto}caption{text-align:left;font-weight:bold;padding:14px}button{border:0;background:transparent;font:inherit;color:inherit;cursor:pointer}#detail{position:sticky;bottom:0;background:#123746;color:white;padding:12px;line-height:1.7}</style>
<h1>题目语义改动能否改善 KT？</h1><p>九章三年级 · 开发 fold 0 · seed 42 · 327 名学生 · 5,063 个目标。按骨干对照无指令 Qwen 整题，第一行给出原值，其他行给出差值。绿色代表改善，橙色代表下降。点击单元格查看指标、覆盖和轮次。</p>
<label>指标 <select id="metric"><option value="windowauclate_mean">整体 AUC · windowauclate_mean</option><option value="macro">学生平均 AUC</option><option value="std">学生间标准差（越低越好）</option><option value="span">极差（越低越好）</option><option value="first5">前五次预测 AUC</option><option value="acc">准确率</option></select></label>
<div id="tab"></div><div id="detail" aria-live="polite">小样本仅修改部分题目，其他题保留原整题向量。不同覆盖的结果无法直接排名。</div>
<script>const data=PAYLOAD, keys=['akt','dkt','sakt','simplekt','dkvmn'], select=document.getElementById('metric'),panel=document.getElementById('detail');
function draw(){const key=select.value, inc=['std','span'].includes(key)?-1:1, tags=data.filter(r=>r.model=='akt').map(r=>r.tag);
const repr=n=>(n>0?'+':'')+n.toFixed(6);
let html='<table><tr><th>语义输入</th><th>改动题数</th><th>AKT</th><th>DKT</th><th>SAKT</th><th>SimpleKT</th><th>DKVMN</th></tr>';
for(const t of tags){const rows=keys.map(k=>data.find(r=>r.tag==t&&r.model==k)),b=t==='plain-all';
if(t==='process'||t==='c19a')html+='<tr><th colspan="7">'+(t==='process'?'全题库 · 9,292 题':'小样本 · 生成语料和负对照')+'</th></tr>';
html+='<tr><th>'+rows[0].label+'</th><td>'+rows[0].changed+'</td>';
for(const r of rows){const d=+r['delta_'+key],c=d*inc>0?'32,162,127':'238,128,57',alpha=Math.min(.62,Math.abs(d)/(key==='macro'||key==='std' ? .035 : .005)*.55);
html+='<td style="background:'+(b?'#dde8ed':'rgba('+c+','+alpha+')')+'"><button onclick="inspect('+data.indexOf(r)+')">'+(b?(+r[key]).toFixed(6):repr(d))+'</button></td>'}html+='</tr>'}
document.getElementById('tab').innerHTML=html+'</table>'}
function inspect(i){const r=data[i],k=select.value;panel.textContent=r.label+' · '+r.model+' · '+k+' = '+Number(r[k]).toFixed(6)+' · 训练 / 最佳轮次 '+r.epochs+' / '+r.best+' · 直接覆盖 '+r.direct+' · 含历史 '+r.prefix+' · 个人 AUC 升 / 降 / 平 '+r.improved+' / '+r.degraded+' / '+r.same+' · 整体 AUC 差值 95% 区间 ['+(+r.ci_low).toFixed(5)+', '+(+r.ci_high).toFixed(5)+']'}
select.onchange=()=>{draw();panel.textContent='点击单元格查看结果。'};draw()</script></html>"""
    (O/'OPERA-KT.html').write_text(html.replace('PAYLOAD',payload))
def pack():
    O.mkdir(exist_ok=True,parents=True)
    from kt_tables import tables
    tables()
    heat()
    rows=[]
    for f in sorted(C.glob('runs/*/*/*/verified.json')):
        d=f.parent
        info=read(f)
        z=read(d/'validation_window/all_results.json')
        assert info['epoch']==z['epochs'] and info['sha']==digest(d/'last.pt')
        assert z['weights']==digest(d/'best.pt') and z['split']=='validation_window'
        rows.append(dict(seed=d.parents[1].name,model=d.parent.name,arm=d.name,epochs=z['epochs'],best=z['best_epoch'],
                         steps=info['steps'],weights=z['weights'],predictions=digest(d/'validation_window/predictions.json'),
                         **{k:z[k] for k in [A,'macro','std','span','targets','students','single_class','single_targets','low','high']}))
    print('verified',len(rows),sum(r['epochs'] for r in rows),sum(r['steps'] for r in rows))
    assert len(rows)==131
    with (C/'runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    shutil.copyfile(C/'metrics.csv',O/'OPERA-KT.csv')
    (O/'OPERA-KT.md').write_text('\n\n'.join(p.read_text() for p in [Path('kt_result.md'),C/'matrix.md',C/'supplement.md',Path('kt_reproduce.md')]))
    with zipfile.ZipFile(O/'OPERA-KT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for mask in ['kt_*.py','kt_*.md','kt_queue.sh','test_kt_material.py','edu_*.py','edu_graph_ref.json','model.py','train.py','windows.py','geo_check.py','cold_interval.py','instruct_embed.py','explain.py','prepare.py','job.py','cold_views_encode.py','cold_verify.py','cross_mechanism.py','cold_eval.py']:
            for p in Path('.').glob(mask):z.write(p,'scripts/opera/'+p.name)
        for f in ['metrics.csv','paired.csv','controls.csv','scope.csv','repeat.csv','pairs.csv','runs.csv','tests.log','queue.txt','matrix.md']:
            z.write(C/f,'results/'+f)
        for p in C.glob('phase*/*jobs.tsv'):z.write(p,'results/'+str(p.relative_to(C)))
        for p in C.glob('vectors/*/changed.json'):z.write(p,'results/'+str(p.relative_to(C)))
        for f in ['OPERA-KT.md','OPERA-KT.html']:z.write(O/f,f)
    with zipfile.ZipFile(O/'OPERA-KT.zip') as z:assert z.testzip() is None
if __name__=='__main__':pack()
