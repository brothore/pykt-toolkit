"""CPU-only, append-only preparation after the accepted real-window dataset."""
import argparse
import gzip
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from prediction_progress import atomic_json,digest


def half_distractions(full,related):
    if len(full)!=len(related):raise ValueError('Target count mismatch')
    rows=[]
    for a,b in zip(full.to_dict('records'),related.to_dict('records')):
        ai=np.fromstring(a['source_qidx'],sep=',',dtype=int);bi=np.fromstring(b['source_qidx'],sep=',',dtype=int)
        am=np.fromstring(a['selectmasks'],sep=',',dtype=int);bm=np.fromstring(b['selectmasks'],sep=',',dtype=int)
        target=ai[am==1];other=bi[bm==1]
        if a['uid']!=b['uid'] or len(target)!=1 or not np.array_equal(target,other):raise ValueError('Target identities differ')
        selected=set(bi[bi>=0]);omitted=[int(i) for i in ai if i>=0 and i not in selected]
        selected.update(omitted[::2]);positions=[i for i,q in enumerate(ai) if q>=0 and q in selected]
        out={k:a[k] for k in ['uid','fold']}
        for k in ['questions','concepts','responses','timestamps','usetimes','source_qidx','selectmasks']:
            if k in a:
                fields=str(a[k]).split(',');out[k]=','.join([fields[i] for i in positions]+['-1']*(200-len(positions)))
        rows.append(out)
    return pd.DataFrame(rows)


def save_view(out,name,frame,audit,cfg):
    csv=out/(name+'.csv');ap=out/(name+'.audit.json.gz')
    frame.to_csv(csv,index=False)
    with gzip.GzipFile(filename=str(ap),mode='wb',mtime=0) as f:f.write(json.dumps(audit,ensure_ascii=False,allow_nan=False).encode())
    from pykt.datasets.que_data_loader import KTQueDataset
    ds=KTQueDataset(str(csv),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='test',aug_probs={})
    n=int((ds.dori['smasks'][:,1:]!=-1).sum());expected=sum(str(x).split(',').count('1') for x in frame.selectmasks)
    if n!=expected:raise ValueError('Real container target count mismatch')
    return dict(csv=str(csv),audit=str(ap),csv_sha256=digest(csv),audit_sha256=digest(ap),windows=len(ds),scored_targets=n,real_container_passed=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--kind',choices=['progressive','simulation'],required=True);a=p.parse_args();root=a.root.resolve();out=root/'generated';marker=out/(a.kind+'_ready.json')
    if marker.exists():
        prior=json.loads(marker.read_text())
        for v in prior['views'].values():
            if digest(Path(v['csv']))!=v['csv_sha256'] or digest(Path(v['audit']))!=v['audit_sha256']:raise ValueError('Accepted view altered')
        return
    try:
        end=time.time()+86400
        while not (out/'views_ready.json').exists():
            if (out/'preparation_failed.json').exists():raise ValueError('Base views failed')
            if time.time()>end:raise TimeoutError('Base views not ready within24h')
            time.sleep(10)
        ready=json.loads((out/'views_ready.json').read_text());plan=json.loads((root/'design.json').read_text());cfg=json.loads((Path(plan['baseline_checkpoint'])/'config.json').read_text())['data_config']
        full=pd.read_csv(ready['views']['full199']['csv']);views={};inputs=[Path(__file__),Path(ready['views']['full199']['csv'])]
        if a.kind=='progressive':
            related=pd.read_csv(ready['views']['related199']['csv']);inputs.append(Path(ready['views']['related199']['csv']))
            frame=half_distractions(full,related)
            views['partial199']=save_view(out,'partial199',frame,dict(mode='related_plus_half_real_distractions',fold0_used=False,target_set='same as full199/related199',inputs={str(p):digest(p) for p in inputs},all_labels_real=True),cfg)
            views['related199']=ready['views']['related199'];views['full199']=ready['views']['full199']
        else:
            wp=root/'expert_phase/weak_training_uids.json'
            while not wp.exists():
                if time.time()>end:raise TimeoutError('Training weak UID prerequisites not ready')
                time.sleep(10)
            from gru_student_simulator import simulate_training_views
            import gru_student_simulator
            inputs.extend([wp,Path(gru_student_simulator.__file__)])
            weak=json.loads(wp.read_text())['weak_uids'];rawfile=Path(cfg['dpath'])/cfg['train_valid_original_file_quelevel'];inputs.append(rawfile);raw=pd.read_csv(rawfile)
            # Match the true-label replay control to exactly the same templates.
            replay=full[full.uid.isin(weak)].reset_index(drop=True)
            views['real_weak_templates']=save_view(out,'real_weak_templates',replay,dict(fold0_used=False,all_labels_real=True,weak_uid_source=str(wp)),cfg)
            for persistence in [.25,0,.5]:
                frame,audit=simulate_training_views(raw,full,weak,seed=42,persistence=persistence)
                if len(frame)!=len(replay):raise ValueError('Simulator/control row count mismatch')
                name=f'simulator_p{round(persistence*100)}';views[name]=save_view(out,name,frame,audit,cfg)
        atomic_json(marker,dict(passed=True,kind=a.kind,views=views,input_identity={str(p):digest(p) for p in inputs},fold0_used=False))
    except BaseException as e:
        atomic_json(out/(a.kind+'_failed.json'),dict(error=repr(e),time=time.time()));raise


if __name__=='__main__':main()
