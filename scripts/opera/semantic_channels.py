"""G7 end-to-end projections of static question and option channels."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from semantic_oof import bank,unit,R,read,save,digest
from semantic_bag import G5,ROOT as G6,validate,REF,write_prediction,metrics,blend,report

ROOT=R/'semantic_g7'
ARMS=dict(whole='整题直投影',roles='正确和干扰解释投影',both='整题和解释投影',shuffle='组合错题置换')
SEEDS=range(42,47)


def sources():
    x=bank()[0]
    p=R/'semantic_ab'
    assert digest(p/'components.npy')==read(p/'components.json')['sha256']
    vec=np.load(p/'components.npy',mmap_mode='r')
    pos=np.zeros_like(x)
    neg=np.zeros_like(x)
    i=0
    for q,j,lines in read(p/'records.json'):
        a=vec[i:i+len(lines)]
        assert 1<=j<len(a)
        i+=len(a)
        pos[q]=a[j]
        neg[q]=np.delete(a[1:],j-1,axis=0).mean(0)
    assert i==len(vec)
    for v in [pos,neg]:
        ids=v.any(1)
        assert ids.sum()==9243
        v[ids]=unit(v[ids]-v[ids].mean(0))
    return [x,pos,neg]


class Project(nn.Module):
    def __init__(self,n,channels):
        super().__init__()
        self.proj=nn.ModuleList(nn.Linear(1024,16,bias=False) for _ in range(channels))
        self.drop=nn.Dropout(.5)
        self.head=nn.Sequential(nn.Linear(n+16*channels,64),nn.SiLU(),nn.Dropout(.25),
                                nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x,ids,views):
        h=[p(self.drop(a[ids]))*4 for a,p in zip(views,self.proj)]
        return self.head(torch.cat([x]+h,1)).flatten()


def load():
    data=validate()
    z=[]; ids=[]
    hashes=dict(code=digest(Path(__file__)))
    for (_,_,meta),tag in zip(data,['train','dev']):
        p=G5/(tag+'.npz')
        hashes[tag]=digest(p)
        assert read(p.with_suffix('.json'))==dict(sha=hashes[tag],source=meta['sha'],code=digest(Path('semantic_scale.py')))
        z.append(np.load(p)['scale'])
        ids.append(torch.tensor([i for u,i,y in meta['records']]))
    mu=z[0].mean(0); sd=np.maximum(1e-5,z[0].std(0))
    a,b=[torch.tensor(((v-mu)/sd).clip(-5,5),dtype=torch.float32) for v in z]
    for file in ['components.npy','records.json']:
        hashes[file]=digest(R/'semantic_ab'/file)
    hashes['source']=digest(R/'embed1/vectors/plain-all/question_embeddings_overall.npy')
    return a,b,ids,torch.tensor(data[0][1],dtype=torch.float32),data[1][2]['records'],hashes


def member(k,seed,views,data):
    a,b,ids,y,records,hashes=data
    conf=dict(hashes,arm=k,seed=seed)
    path=ROOT/k
    path.mkdir(exist_ok=True)
    ck=path/f'{seed}.pt'
    info=path/f'proof{seed}.json'
    dst=path/f'{seed}.json'
    if info.exists():
        assert read(info)==dict(conf,weights=digest(ck),post=digest(dst))
        return
    torch.manual_seed(seed)
    net=Project(a.shape[1],len(views))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    start=0
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        assert saved['conf']==conf
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        start=saved['epoch']
    for i in range(start,12):
        total=0.
        for ix in torch.randperm(len(a)).split(256):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net(a[ix],ids[0][ix],views),y[ix])
            loss.backward()
            opt.step()
            total+=loss.item()*len(ix)
        tmp=ck.with_suffix('.part')
        torch.save(dict(conf=conf,model=net.state_dict(),epoch=i+1,optimizer=opt.state_dict(),
                        rng=torch.get_rng_state()),tmp)
        tmp.replace(ck)
        print(k,seed,i+1,total/len(a),flush=True)
    with torch.no_grad():
        prob=net.eval()(b,ids[1],views).sigmoid().numpy()
    assert np.isfinite(prob).all()
    rows={}
    for (u,i,label),v in zip(records,prob):
        rows.setdefault(u,[]).append((i,label,float(v)))
    save(dst,rows)
    save(info,dict(conf,weights=digest(ck),post=digest(dst)))


def run(tags):
    torch.use_deterministic_algorithms(True)
    data=load()
    views=[torch.from_numpy(x) for x in sources()]
    rng=np.random.default_rng(384)
    ids=np.arange(len(views[0]))
    perm=ids.copy()
    valid=np.flatnonzero(views[1].numpy().any(1))
    order=rng.permutation(valid)
    perm[order]=np.roll(order,1)
    for k in tags:
        channels={'whole':views[:1],'roles':views[1:],'both':views}.get(k)
        if k=='shuffle':
            channels=[v[perm] for v in views]
        assert channels
        for seed in SEEDS:
            member(k,seed,channels,data)


def finish():
    from compare import compare
    for k in ARMS:
        records=[]; proof=[]
        for seed in SEEDS:
            path=ROOT/k
            info=read(path/f'proof{seed}.json')
            assert info['code']==digest(Path(__file__)) and info['weights']==digest(path/f'{seed}.pt')
            assert info['post']==digest(path/f'{seed}.json')
            records.append(read(path/f'{seed}.json'))
            proof.append(info)
        post=blend(records,[.2]*5)
        save(ROOT/(k+'-ensemble.json'),proof)
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        for name in REF:
            write_prediction(ROOT,name,k,post,digest(ROOT/(k+'-ensemble.json')),.75)
            val=ROOT/name/k/'validation_window'
            save(val/'vs-panel.json',compare(G6/name/'panel/validation_window',val))


if __name__=='__main__':
    if sys.argv[1]=='finish':
        finish()
    elif sys.argv[1] in REF:
        report(ROOT,sys.argv[1],ARMS)
    else:
        run(sys.argv[1:])
