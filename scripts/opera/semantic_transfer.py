"""Fixed interventions on three backbones with a matched Flash parent."""
import sys
from pathlib import Path
import numpy as np
from oof_run import refs
from semantic_bag import blend, read, save, digest, R, metrics
from geo_check import audit_pairs
from compare import compare
from mech_report import run as summarize

ROOT=R/'semantic_g9'
G8=R/'semantic_g8'
LABEL=dict(base='原始 Flash 等权',plain='原始 Qwen 整题',random='随机题目 ID',
           retain='保留 Flash KT 加辅助网络',direct='保留 Qwen KT 加辅助网络')


def parents(name):
    if name=='dkvmn':
        return {k:R/'cross1/dkvmn'/d for k,d in [('base','flash'),('plain','plain-all'),('random','id')]}
    r=refs(name)
    return dict(base=r['opera'],plain=r['base'],random=r['random'])


def run(name):
    paths=parents(name)
    aux=G8/'state-raw.json'
    proof=read(G8/'state-proof.json')
    parts=[]
    for i,m in enumerate(proof,42):
        assert m['sha']==digest(G8/'state'/f'seed{i}.pt')
        parts.append(read(G8/'state'/f'{i}.json'))
    v=read(aux)
    assert len(parts)==5
    check=blend(parts,[.2]*5)
    for u in v:
        assert [list(r) for r in check[u]]==v[u]
    out=ROOT/name
    out.mkdir(parents=True,exist_ok=True)
    results={}
    for key,path in paths.items():
        if key!='base':
            p=out/key
            if not p.exists():
                p.symlink_to(path,target_is_directory=True)
            assert p.resolve()==path.resolve()
        results[key]=audit_pairs(path)
    for key,pkey in [('retain','base'),('direct','plain')]:
        p=paths[pkey]
        ref=p/'validation_window'
        c=read(ref/'all_results.json')
        assert c['weights']==digest(p/'best.pt')
        assert c['config']['seed']==42 and c['config']['fold']==0 and not c['config']['test']
        rows=blend([read(ref/'predictions.json'),v],[.25,.75])
        dest=out/key
        if key=='direct' and name!='dkvmn':
            if not dest.exists():
                dest.symlink_to(G8/name/'state',target_is_directory=True)
            assert dest.resolve()==(G8/name/'state').resolve()
            old=read(dest/'validation_window/predictions.json')
            assert {u:[list(r) for r in l] for u,l in rows.items()}==old
        else:
            val=dest/'validation_window'
            val.mkdir(parents=True,exist_ok=True)
            link=dest/'best.pt'
            if not link.exists():
                link.symlink_to(p/'best.pt')
            assert digest(link)==c['weights']
            stats,s=metrics(rows)
            c.update(stats)
            c['config'].update(parent=str(p),out=str(dest),auxiliary='G8 state',auxiliary_sha=digest(aux),auxiliary_weight=.75)
            save(val/'scores.json',s)
            save(val/'predictions.json',rows)
            save(val/'all_results.json',c)
        results[key]=audit_pairs(dest)
        diff=compare(ref,dest/'validation_window')
        print(name,key,results[key]['windowauclate_mean'],diff['delta'],flush=True)
    save(out/'audit.json',results)
    summarize(name,ROOT,['random','plain','retain','direct'],paths['base'],
              [('direct','plain'),('direct','retain'),('retain','plain')],LABEL)


if __name__=='__main__':
    run(sys.argv[1])
