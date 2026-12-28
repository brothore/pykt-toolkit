"""G1 static semantic transforms and bounded fold-zero development trials."""
import os
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
from option_run import inputs, baseline, DATA, F, digest, read, write, compare
from option_tables import unit, FILE

ROOT = F.parent / 'geo1'
LABEL = dict(center='减去题库均值', orth='移除均值方向', mix='注入同题 Flash 残差', sham='注入错题 Flash 残差')
def groups(route):
    return [('center','orth')] + ([('sham','mix')] if route=='direct' else [])

def source(route):
    _,i,v=inputs(route)
    m=read(v/'manifest.json')
    assert digest(v/FILE)==m['sha256'] and digest(i/'map.json')==m['map_hash']
    return np.load(v/FILE),m

def variants(route,x,flash):
    keep=x.any(1)
    mu=x[keep].mean(0)
    axis=unit(mu)
    yield 'center', x-mu
    yield 'orth', x-(x@axis)[:,None]*axis
    if route=='direct':
        assert keep.all()
        ids=np.flatnonzero(flash.any(1))
        rng=np.random.default_rng(174)
        z=flash[ids]
        delta=unit(z-z.mean(0))[:,rng.permutation(x.shape[1])]
        delta*=rng.choice([-1,1],size=x.shape[1])
        order=rng.permutation(len(ids))
        for k,rows in [('sham',np.roll(order,1)),('mix',order)]:
            a=unit(x)
            a[ids[order]]+=0.5*delta[rows]
            yield k,a

def prepare(route):
    import torch
    from train import sequences
    from model import Questions,Opera
    d=ROOT/route
    d.mkdir(parents=True,exist_ok=True)
    _,i,v=inputs(route)
    flash,fm=source('flash')
    x,m=source(route)
    assert m['map_hash']==fm['map_hash']
    t=next(t for _,t,n in sequences(DATA,i,'train_valid_sequences_quelevel.csv',0,'train') if n>=10)
    q,r=t[:2,:10].unsqueeze(1)
    files=[Path(p).resolve() for p in ('semantic_geo.py','model.py','train.py','windows.py','option_run.py','option_tables.py','semantic_geo.md')]
    for k,a in variants(route,x,flash):
        p=d/k
        (p/'data').mkdir(parents=True)
        y=unit(a)*np.linalg.norm(x,axis=1,keepdims=True)
        if k in ('mix','sham'):
            y[~flash.any(1)]=x[~flash.any(1)]
        assert np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1),rtol=1e-5)
        np.save(p/FILE,y)
        write(p/'data/no_q.json',read(v/'data/no_q.json'))
        write(p/'manifest.json',dict(m,qa='G1 '+route+k,sha256=digest(p/FILE),source=m['sha256'],flash_hash=fm['sha256'],transform=digest(Path(__file__))))
        files.extend([p/'manifest.json',p/FILE,p/'data/no_q.json'])
        table=Questions(i,p,'full',64)
        for name in ('dkt','akt'):
            model=Opera(table,name).eval()
            out=model(q,r)
            out.sum().backward()
            assert torch.isfinite(out).all() and table.semantic.weight.grad.norm()>0
            table.zero_grad()
            del model
        print(k,'mean norm ratio',np.linalg.norm(y.mean(0))/np.linalg.norm(x.mean(0)))
    write(d/'ready.json',{str(p):digest(p) for p in files+[i/'items.json',i/'map.json',DATA/'train_valid_sequences_quelevel.csv']})

def run(route,name):
    d=ROOT/route
    _,i,_=inputs(route)
    for p,h in read(d/'ready.json').items():
        assert digest(Path(p))==h
    (d/name).mkdir(exist_ok=True)
    for group in groups(route):
        for k in group:
            out=d/name/k
            val=out/'validation_window'
            for path,args in [(out,['train.py',DATA,i,out,'--semantic',d/k,'--model',name,'--mode','full','--device','cuda']),(val,['windows.py',out])]:
                if not (path/'all_results.json').exists():
                    cmd=[sys.executable,'-u',*map(str,args)]
                    env=os.environ.copy()
                    if path==val:
                        env['CUDA_VISIBLE_DEVICES']=''
                    with subprocess.Popen(cmd,env=env) as proc:
                        print(time.time(),proc.pid,cmd,flush=True)
                        if proc.wait():
                            raise RuntimeError(cmd)
            c=compare(baseline(name,route)/'validation_window',val)
            write(val/'vs-ref.json',c)
            s=read(val/'all_results.json')
            assert s['targets']==5063 and s['two_class']==219 and not s['config']['test']
            print('DONE',k,s['epochs'],s['windowauclate_mean'],s['macro'],s['std'],flush=True)
            if c['passed'] and k!='sham':
                break

def report(route,name):
    from mech_report import run as summarize
    d=ROOT/route
    tags=[]
    for group in groups(route):
        for k in group:
            c=read(d/name/k/'validation_window/vs-ref.json')
            tags.append(k)
            if c['passed'] and k!='sham':
                break
    summarize(name,d,tags,baseline(name,route),[('mix','sham'),('orth','center')],dict(LABEL,base='Flash 等权' if route=='flash' else 'Qwen 无指令整题'))

if __name__=='__main__':
    {'prepare':prepare,'run':run,'report':report}[sys.argv[1]](*sys.argv[2:])
