"""Static tag-order sensitivity check. The rubric is an assistant-built diagnostic."""
from edu_taxonomy import build as tax_request
from edu_split import ROOT,groups,read,save,sha,json,validate
from edu_split_audit import collect,cue_ok
import csv
from collections import Counter

def check_tax(q,t):
    d=ROOT/t/str(q['id'])
    req=tax_request(q,t)
    assert read(d/'request.json')==req
    rec=read(d/'record.json')
    m=read(d/'identity.json')
    f=d/m['file']
    assert sha(f)==m['sha']
    if not rec.get('output'):return {}
    raw=read(f)['choices'][0]
    assert json.loads(raw['message']['content'])==rec['output'] and raw['finish_reason']=='stop'
    validate(rec['output'],req['response_format']['schema'])
    return rec['output']

def run():
    rub=read(ROOT/'edu_skill_rubric.json')
    rows=[]
    for k,qs in groups().items():
        if k=='probe':continue
        for q in qs:
            i=q['id']
            accepted=rub[str(i)].split()
            r=dict(split=k,id=i,accepted=' '.join(accepted))
            for t in ('skill','forward','reverse'):
                a=collect(q,t) if t=='skill' else check_tax(q,t)
                r[t]=a.get('primary','')
                r[t+'_cue']=int(cue_ok(q,a))
                r[t+'_hit']=int(r[t] in accepted)
            r['agree']=int(bool(r['forward']) and r['forward']==r['reverse'])
            r['stable']=r['agree']*r['forward_cue']*r['reverse_cue']
            r['stable_hit']=r['stable']*r['forward_hit']
            rows.append(r)
    with (ROOT/'taxonomy.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ('old','fresh','all'):
        sel=[r for r in rows if k in (r['split'],'all')]
        print(k,{field:sum(r[field] for r in sel) for field,z in rows[0].items() if type(z)==int and field!='id'})
    for t in ('skill','forward','reverse'):print(t,Counter(r[t] for r in rows))
    print('disagree',[r['id'] for r in rows if not r['agree']])
    print('stable mismatch',[r['id'] for r in rows if r['stable'] and not r['stable_hit']])
    for stage in ['core','extra','forward','reverse']:
        data=read(ROOT/(stage+'_v2' if (ROOT/(stage+'_v2')/'rows.json').exists() else stage)/'rows.json')
        print(stage,len(data),sum(r['usage']['completion_tokens'] for r in data),Counter(r['finish'] for r in data))
if __name__=='__main__':run()
