"""Matched Flash and Qwen KT predictions with cross-fitted curriculum features."""
import sys
from semantic_order import ROOT,G9,ARMS,save,read,digest,parents,blend,metrics,compare,audit_pairs,summarize


def run(name,root_dir=ROOT,arms=ARMS,verify_members=True):
    refs=parents(name)
    base=refs['base']
    root=root_dir/name
    root.mkdir(exist_ok=True)
    labels=dict(base='原始 Flash 等权',plain='原始 Qwen 整题',retain='G9 保留 Flash',direct='G9 保留 Qwen')
    pairs=[]
    tags=[]
    for key,src in [('plain',refs['plain']),('retain',G9/name/'retain'),('direct',G9/name/'direct')]:
        p=root/key
        if not p.exists():
            p.symlink_to(src,target_is_directory=True)
        assert p.resolve()==src.resolve()
        tags.append(key)
    checks={}
    for k,label in arms.items():
        p=root_dir/(k+'-raw.json')
        if verify_members:
            proof=read(ROOT/(k+'-proof.json'))
            assert len(proof)==5
            members=[]
            for i,m in enumerate(proof,42):
                assert m['sha']==digest(ROOT/k/f'seed{i}.pt')
                members.append(read(ROOT/k/f'{i}.json'))
            aux=blend(members,[.2]*5)
            assert {u:[list(t) for t in v] for u,v in aux.items()}==read(p)
        else:
            aux=read(p)
            assert digest(p)==read(root_dir/"verified.json")[k]
        for src,control,prefix in [('base','retain','F'),('plain','direct','Q')]:
            ref=refs[src]
            c=read(ref/'validation_window/all_results.json')
            ck=ref/'best.pt'
            assert digest(ck)==c['weights'] and c['config']['model']==name
            assert c['config']['seed']==42 and c['config']['fold']==0 and not c['config']['test']
            key=prefix+'_'+k
            labels[key]=prefix+' '+label
            dest=root/key
            val=dest/'validation_window'
            val.mkdir(parents=True,exist_ok=True)
            link=dest/'best.pt'
            if not link.exists():
                link.symlink_to(ck)
            assert link.resolve()==ck.resolve()
            rows=blend([read(ref/'validation_window/predictions.json'),aux],[.25,.75])
            stats,s=metrics(rows)
            c.update(stats)
            c['config'].update(parent=str(ref),out=str(dest),auxiliary=k,auxiliary_sha=digest(p),auxiliary_weight=.75)
            save(val/'predictions.json',rows)
            save(val/'scores.json',s)
            save(val/'all_results.json',c)
            tags.append(key)
            pairs.append((key,control))
            if src=='plain':
                pairs.append((key,src))
            checks[key]=audit_pairs(dest)
            print(name,key,c['windowauclate_mean'],c['macro'],flush=True)
    save(root/'audit.json',checks)
    summarize(name,root_dir,tags,base,pairs,labels)


if __name__=='__main__':
    run(sys.argv[1])
