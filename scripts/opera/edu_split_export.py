"""Illustrative sidecar only. Never feed audit labels or observed responses into KT."""
import csv,hashlib
from edu_split import ROOT,read,save,Path
from edu_split_audit import collect,groups
from edu_tax_audit import check_tax

def publish():
    review={int(r['id']):r for r in csv.DictReader(open('edu_practice_review.csv'))}
    aud={int(r['id']):r for r in csv.DictReader(open(ROOT/'audit.csv'))}
    tax={int(r['id']):r for r in csv.DictReader(open(ROOT/'taxonomy.csv'))}
    assert len(aud)==48 and set(review)==set(aud)==set(tax)
    examples=[]
    for split,qs in groups().items():
        if split=='probe':continue
        for q in qs:
            i=q['id'];r=aud[i];t=tax[i]
            out=dict(id=i,kind='illustration',split=split)
            if review[i]['decision']=='yes' and r['exercise']=='agree':
                x=collect(q,'exercise')
                v=collect(dict(id=i,stem=x['question']),'verify')
                out['exercise']=dict(question=x['question'],answer=x['answer'],check=v['check'])
            if i in (2333,7980):
                e=collect(q,'error')
                assert r['error'].startswith('mapped_')
                key=r['error'][-1]
                out['hypothesis']=dict(reason=e['reason'],expression=e['expression'],option=key,value=q['options'][key])
            if 'exercise' in out or 'hypothesis' in out:
                if t['stable_hit']=='1' and i!=8137:out['operation']=check_tax(q,'forward')
                examples.append(out)
    save(ROOT/'examples.json',examples)
    print('field examples',len(examples),{k:sum(k in x for x in examples) for k in ('operation','exercise','hypothesis')})
    for p in ROOT.glob('*/[0-9]*/*.raw'):assert p.stat().st_size
if __name__=='__main__':publish()
