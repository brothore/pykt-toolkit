"""Aggregate the fixed development study, no raw student data in distribution."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np

R=Path('/data/opera-review')
DEST=Path('/mnt/data/OPERA-G7-G12')
CODE='''semantic_channels.py semantic_channels_check.py semantic_discrimination.py
semantic_discrimination_check.py semantic_transfer.py semantic_order.py
semantic_order_report.py semantic_capacity.py semantic_capacity_check.py semantic_late.py
semantic_summary.py test_semantic_oof.py'''.split()


def read(p):
    return json.loads(p.read_text())


def package():
    details=[]
    rows=[]
    docs=Path('semantic_update.md').read_text()
    with ZipFile(DEST.with_suffix('.zip'),'x',compression=ZIP_DEFLATED) as z:
        for p in CODE+['semantic_update.md']+[f'semantic_g{k}.md' for k in range(7,13)]:
            z.write(p,'scripts/opera/'+p)
        for k in range(7,13):
            root=R/f'semantic_g{k}'
            for name in (['akt','dkt'] if k<9 else ['akt','dkt','dkvmn']):
                p=root/name
                d=p/'report'
                details.extend([f'\n# G{k} {name.upper()}\n',(d/'summary.md').read_text()])
                a=np.load(d/'bootstrap.npz')
                assert all(len(a[tag])==5000 for tag in a.files)
                flash='opera' if k<9 else 'base'
                plain='base' if k<9 else 'plain'
                def result(t):
                    if t=='base':
                        path=(R/'semantic_g9'/name/'plain') if k<9 else (R/'semantic_g7'/name/'opera' if name!='dkvmn' else R/'cross1/dkvmn/flash')
                    else:
                        path=p/t
                    return read(path/'validation_window/all_results.json')
                for t in a.files:
                    m=result(t)
                    assert m['targets']==5063 and m['two_class']==219 and m['split']=='validation_window'
                    assert not m['config']['test'] and m['config']['seed']==42 and m['config']['fold']==0
                    v=m['windowauclate_mean']
                    row=dict(stage=k,model=name,arm=t,epochs=m['epochs'],best=m['best_epoch'],
                             windowauclate_mean=v,macro=m['macro'],std=m['std'],span=m['span'])
                    for base,label in [(flash,'flash'),(plain,'plain')]:
                        lo,hi=np.quantile(a[t]-a[base],[.025,.975])
                        row.update({f'vs_{label}':v-result(base)['windowauclate_mean'],
                                    f'lower_{label}':lo,f'upper_{label}':hi})
                    row['vs_v3']=v-read(R/'mech3'/name/'decay/validation_window/all_results.json')['windowauclate_mean'] if name!='dkvmn' else None
                    rows.append(row)
            for pattern in ['*/report/summary.md','*/report/groups.json','*/report/paired.json','*/diagnostics.json','*/audit.json','check.json','check.log','*.sh','a.log','b.log','wide.log','narrow.log','assignment.log','template.log','synthetic.log','jobs.txt']:
                for f in root.glob(pattern):
                    z.write(f,str(f.relative_to(R)))
        md=docs+'\n'+'\n'.join(details)
        DEST.with_suffix('.md').write_text(md)
        with DEST.with_suffix('.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for suffix in ['.csv','.md']:
            p=DEST.with_suffix(suffix)
            z.write(p,p.name)
        z.writestr('SHA256SUMS',''.join(hashlib.sha256(z.read(n)).hexdigest()+'  '+n+'\n' for n in z.namelist()))
    print(len(rows),'table rows including repeated baselines')


if __name__=='__main__':
    package()
