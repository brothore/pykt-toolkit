"""C24 traceable sparse generation ablations and full C18 views."""
from kt_bridge import C,R,I,FILE,read,save,digest,folder,Path
import numpy as np
from edu_math import incorrect
from edu_plan_audit import parse
from edu_split import groups
from edu_generation import cases
from edu_graph import samples
from edu_check import norm

ARMS=['c19a','c19b','c19c','solve','skill','forward','reverse','edges','shape','plan','extras']
ALL=['guide-all','load','clean','trap','mean','blend','stemmix','contrast']
def unit(x):
    n=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(x).all() and (n>0).all()
    return x/n

def get(k):
    p=folder(k);m=read(p/'manifest.json')
    assert m['map_hash']==digest(I/'map.json') and m['items_hash']==digest(I/'items.json')
    assert m['sha256']==digest(p/FILE) and read(p/'data/no_q.json')==[]
    a=np.load(p/FILE)
    assert a.shape==(9292,1024) and a.dtype==np.float32 and np.isfinite(a).all()
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),m['scale'],rtol=1e-5)
    return a

def record(p,old=False):
    meta=read(p/('response.json' if old else 'identity.json'))
    f=p/meta['raw' if old else 'file']
    assert digest(f)==meta['sha']
    r=read(p/('check.json' if old else 'record.json'))
    x=r.get('output')
    if x:
        raw=read(f)['choices'][0]
        import json
        assert raw['finish_reason']=='stop' and json.loads(raw['message']['content'])==x
    return x

def render(t,x,q):
    if not x:return ''
    if 'choice' in x and x['choice']!=q['answer']:return ''
    if any(incorrect(z) for z in x.get('steps',[])):return ''
    if t=='c19a':parts=[x['demand'],x['obstacle']]
    elif t in ('c19b','c19c','solve'):
        parts=[x.get('skill',''),x.get('level',''),*x['steps'],x.get('barrier','')]
    elif t in ['skill','forward','reverse']:
        parts=[x['primary'],x['action'],x.get('load','')]
    else:
        s,labels,actions=parse(x,t)
        if s=='invalid':return ''
        parts=[*labels,s,*actions]
    return '。'.join(z.strip() for z in parts if z.strip())

def material():
    items=read(I/'items.json')
    m=read(I/'map.json')
    assert len(items)==9292 and all(q['id']==i==m[q['qid']] for i,q in enumerate(items))
    data={t:{} for t in ARMS}
    for t in ARMS[:-1]:
        if t.startswith('c19'):
            paths={q['id']:R/'edu_generation'/(t[-1].upper()+'-'+split)/str(q['id']) for split in (['dev'] if t=='c19a' else ['dev','hold']) for q in cases(split) if q['id']>=0}
        elif t in ('edges','shape','plan'):
            paths={q['id']:R/'edu_graph'/t/str(q['id']) for q in samples()[0]}
        else:paths={q['id']:R/'edu_split'/t/str(q['id']) for k,qs in groups().items() if k!='probe' for q in qs}
        for i,p in paths.items():
            assert int(p.name)==i and i>=0
            import json
            msg=read(p/'request.json')['messages'][0]['content']
            assert json.dumps(items[i]['stem'],ensure_ascii=False) in msg and json.dumps(items[i]['options'],ensure_ascii=False) in msg
            v=render(t,record(p,t.startswith('c19')),items[i])
            if v:data[t][i]=v
    for r in read(R/'edu_split/examples.json'):
        parts=[]
        if 'hypothesis' in r:parts.append('可能的误区：'+r['hypothesis']['reason'])
        if 'exercise' in r:parts.append('简化练习：'+r['exercise']['question']+' 答案：'+r['exercise']['answer'])
        if parts:data['extras'][r['id']]='。'.join(parts)
    return data

def write(k,a,changed,qa,extra):
    dst=folder(k);(dst/'data').mkdir(exist_ok=True,parents=True)
    assert a.shape==(9292,1024) and np.isfinite(a).all()
    base=read(folder('plain-all')/'manifest.json')
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),base['scale'],rtol=1e-5)
    changed=sorted(changed)
    assert changed and changed==np.where((a!=get('plain-all')).any(1))[0].tolist()
    if (dst/'manifest.json').exists():
        np.testing.assert_array_equal(get(k),a);return
    np.save(dst/FILE,a.astype(np.float32))
    save(dst/'data/no_q.json',[])
    save(dst/'changed.json',changed)
    save(dst/'manifest.json',dict(mode='full',scale=base['scale'],model=base['model'],map_hash=base['map_hash'],items_hash=base['items_hash'],
        sha256=digest(dst/FILE),qa=qa,coverage=1.,changed=len(changed),changed_sha=digest(dst/'changed.json'),extra=extra,code=digest(Path(__file__))))

def encode(lines):
    from instruct_embed import AutoModel,AutoTokenizer,WEIGHTS,torch
    tok=AutoTokenizer.from_pretrained(WEIGHTS,padding_side='left',local_files_only=True)
    model=AutoModel.from_pretrained(WEIGHTS,dtype=torch.bfloat16,local_files_only=True).eval().cuda()
    ids=tok(lines,padding=False,truncation=False)['input_ids']
    assert max(map(len,ids))<=1024 and all(s[-1]==tok.convert_tokens_to_ids('<|endoftext|>') for s in ids)
    out=np.empty((len(ids),1024),np.float32)
    order=sorted(range(len(ids)),key=lambda i:len(ids[i]))
    for j in range(0,len(ids),32):
        idx=order[j:j+32]
        b=tok.pad({'input_ids':[ids[i] for i in idx]},padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            out[idx]=torch.nn.functional.normalize(model(**b,use_cache=False).last_hidden_state[:,-1].float(),dim=1).cpu().numpy()
    return out

def main():
    data=material()
    orig=get('plain-all');p=unit(orig)
    scale=read(folder('plain-all')/'manifest.json')['scale']
    lines=sorted({v for d in data.values() for v in d.values()})
    save(C/'texts.json',data)
    vecs=encode(lines)
    np.save(C/'pilot_encoded.npy',vecs);save(C/'lines.json',lines)
    for k,d in data.items():
        a=orig.copy();idx=list(d)
        a[idx]=unit(p[idx]+vecs[[lines.index(v) for v in d.values()]])*scale
        write(k,a,idx,'C24 pilot, other rows unchanged plain-all',dict(texts=digest(C/'texts.json'),plain=digest(folder('plain-all')/FILE)))
        print(k,len(d),flush=True)
    views=[unit(get(k)) for k in ('process','load','trap')]
    mean=unit(sum(views))
    delta=unit(sum(unit(x-b) for x,b in zip(views,[p,p,unit(get('clean'))])))
    for k,a in [('mean',mean),('blend',unit(p+mean)),('stemmix',unit(p+unit(get('plain-stem')))),('contrast',unit(p+delta))]:
        write(k,a*scale,range(len(p)),'C18 full multiview',dict(recipe=k))
    for k in ALL+['process']:get(k)
if __name__=='__main__':main()
