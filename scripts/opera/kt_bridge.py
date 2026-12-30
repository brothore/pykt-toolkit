"""C24. Run unmodified pyKT experiments in-process, with local scratch for the last epoch."""
from pathlib import Path
import json,sys,os,time,shutil,argparse,gc
from explain import save
from prepare import digest

R=Path('/data/opera-review')
C=R/'kt_bridge'
I=R/'v4/items/3'
DATA=Path('/data/pykt_datasets/data/jiuzhang_grade3')
FILE='question_embeddings_overall.npy'
NAMES=['akt','dkt','sakt','simplekt','dkvmn']
def read(p):return json.loads(p.read_text())
def folder(k):
    if k in ('plain-all','guide-all','plain-stem'):return R/'embed1/vectors'/k
    if k in ('process','load','clean','trap'):return R/'cold_views'/k
    return C/'vectors'/k

def run(k,model,seed=42,*,variant=None,root=C):
    import train,torch
    d=root/'runs'/str(seed)/model/k
    v=folder(k)
    cfg=argparse.Namespace(src=DATA,items=I,out=d,semantic=v,model=model,mode='full',freeze=False,
        test=False,fusion='concat',device='cuda',lr=.001,hidden=64,batch=64,seed=seed,fold=0,dropout=.2,epochs=200)
    if variant is not None:cfg.variant=variant
    if (d/'all_results.json').exists():
        old=read(d/'all_results.json')['config']
        for key,val in vars(cfg).items(): assert str(val)==str(old[key])
        for f,h in old['hashes'].items(): assert h==digest(Path(f))
        return
    print('start',os.getpid(),model,k,seed,time.time(),flush=True)
    d.mkdir(exist_ok=True,parents=True)
    last=d/'last.pt'
    tmp=Path('/dev/shm')/('opera-'+root.name+'-'+str(seed)+'-'+model+'-'+k+'.pt')
    if tmp.exists():
        assert not last.exists()
        shutil.move(str(tmp),last)
    # Avoid streaming a 110MB optimizer state over the network every epoch.
    original=train.checkpoint
    def checkpoint(p,state):
        original(tmp if p==last else p,state)
        if p==last and last.exists():last.unlink()
    train.checkpoint=checkpoint
    try:
        train.run(cfg)
    finally:
        train.checkpoint=original
        if tmp.exists():
            shutil.copyfile(tmp,d/'last.part')
            (d/'last.part').replace(last)
            tmp.unlink()
    gc.collect()
    print('done',model,k,time.time(),flush=True)

def evaluate(paths):
    import windows,torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for d in paths:
        if not (d/'validation_window/all_results.json').exists():windows.audit(d)
        a=read(d/'validation_window/all_results.json')
        assert a['weights']==digest(d/'best.pt') and a['targets']==5063 and not a['config']['test']
        last=torch.load(d/'last.pt',map_location='cpu',weights_only=False,mmap=True)
        assert last['epoch']==a['epochs'] and last['at']==a['best_epoch'] and last['cfg']==a['config']
        steps=max(int(t['step']) for t in last['optimizer']['state'].values())
        assert steps==21*a['epochs']
        save(d/'verified.json',dict(steps=steps,epoch=last['epoch'],sha=digest(d/'last.pt')))
        del last
if __name__=='__main__':
    cmd,*arms=sys.argv[1:]
    seed=int(os.environ.get('KT_SEED','42'))
    models=os.environ.get('KT_MODELS',','.join(NAMES)).split(',')
    if cmd=='fit':
        for k in arms:
            for name in models:run(k,name,seed)
    if cmd=='eval':
        evaluate([C/'runs'/str(seed)/m/k for k in arms for m in models])
