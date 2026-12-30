from improve_rank import *
L=R/"c27"
def fit(a,v,y,groups,rank,seed,path):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    mu=a.mean(0);sd=np.maximum(a.std(0),1e-5)
    x,z=[torch.tensor(((t-mu)/sd).clip(-5,5),dtype=torch.float32) for t in (a,v)]
    t=torch.tensor(y,dtype=torch.float32)
    net=nn.Sequential(nn.Linear(a.shape[1],64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    rng=np.random.default_rng(seed+900)
    g=torch.Generator().manual_seed(seed+900).get_state()
    losses=[]
    for epoch in range(12):
        total=0.
        for ix in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[ix]).flatten(),t[ix])
            if rank:
                pos=[];neg=[]
                for j in rng.integers(len(groups),size=64):
                    l,r=groups[j];pos.append(r[rng.integers(len(r))]);neg.append(l[rng.integers(len(l))])
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(g)
                    p,n=net(x[pos+neg]).flatten().chunk(2)
                    g=torch.get_rng_state()
                loss=loss+.05*nn.functional.softplus(n-p).mean()
            loss.backward();opt.step();total+=loss.item()*len(ix)
        losses.append(total/len(x))
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),loss=losses,mu=mu,sd=sd,seed=seed,epoch=12,rank=rank),path)
    with torch.no_grad():return net.eval()(z).flatten().sigmoid().numpy()

if __name__=='__main__':
    data=validate()
    xs=[]
    for tag in ('train','dev'):
        p=G8/(tag+'.npz')
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        xs.append(np.load(p)['state'])
    both=pairs(data[0][2]['records'])
    for tag,groups in [('light',both),('long',[(a,b) for a,b in both if len(a)+len(b)>=10])]:
        d=L/tag;d.mkdir(exist_ok=True,parents=True)
        parts=[]
        for seed in range(42,47):
            pred=fit(xs[0],xs[1],data[0][1],groups,True,seed,d/f'{seed}.pt')
            rows={}
            for (u,q,y),p in zip(data[1][2]['records'],pred):rows.setdefault(u,[]).append([q,y,float(p)])
            save(d/f'{seed}.json',rows)
            parts.append(rows)
            print(tag,len(groups),seed,flush=True)
        save(d/'panel.json',blend(parts,[.2]*5))
    save(L/'proof.json',dict(code=digest(Path(__file__)),files={str(f.relative_to(L)):digest(f) for f in L.glob('*/*') if f.is_file()}))
