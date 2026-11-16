"""CPU preparation/audit of real-data views, with original matched controls."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gru_data_windows import build_windows
from prediction_progress import atomic_json,digest


def short_control(frame,length=200):
    rows=[]
    for row in frame.to_dict('records'):
        mask=np.fromstring(row['selectmasks'],sep=',',dtype=int);selected=np.flatnonzero(mask==1).tolist()
        if not selected or selected[0]<1:raise ValueError('Missing real previous context')
        keep=[selected[0]-1]+selected;out={k:v for k,v in row.items() if k in ['uid','fold']}
        for key in ['questions','concepts','responses','timestamps','usetimes','source_qidx']:
            if key in row:
                values=str(row[key]).split(',');out[key]=','.join([values[i] for i in keep]+['-1']*(length-len(keep)))
        out['selectmasks']=','.join(['-1']+['1']*len(selected)+['-1']*(length-len(keep)));rows.append(out)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=root/'generated';out.mkdir(exist_ok=True)
    design=json.loads((root/'design.json').read_text());c=json.loads((Path(design['baseline_checkpoint'])/'config.json').read_text());data=Path(c['data_config']['dpath']);rawfile=data/c['data_config']['train_valid_original_file_quelevel'];nativefile=data/c['data_config']['train_valid_file_quelevel']
    identity={str(p):digest(p) for p in [rawfile,nativefile,Path(__file__),Path(__file__).with_name('gru_data_windows.py')]}
    marker=out/'views_ready.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['input_identity']!=identity:raise ValueError('Generator/input identity changed; issue new view version')
        for info in old['views'].values():
            if digest(info['csv'])!=info['csv_sha256'] or digest(info['audit'])!=info['audit_sha256']:raise ValueError('Generated view altered')
        return
    for name in ['skills_difficult_100.csv','questions_difficult_100.csv']:
        link=out/name
        if not link.exists():link.symlink_to((data/name).resolve())
    raw=pd.read_csv(rawfile);native=pd.read_csv(nativefile);native=native[native.fold.isin([1,2,3,4])];actual=set();offsets=defaultdict(int)
    for row in native.itertuples():
        y=np.fromstring(row.responses,sep=',',dtype=int);sm=np.fromstring(row.selectmasks,sep=',',dtype=int);n=int((y>=0).sum());uid=int(row.uid)
        actual.update((uid,offsets[uid]+i) for i in range(1,n) if sm[i]!=-1);offsets[uid]+=n
    views={}
    def save(name,frame,audit):
        csv=out/(name+'.csv');frame.to_csv(csv,index=False);ap=out/(name+'.audit.json.gz')
        with ap.open('wb') as handle:
            with gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0) as compressed:compressed.write(json.dumps(audit,ensure_ascii=False,allow_nan=False).encode())
        # Real container: loader must preserve exactly the selected target count.
        from pykt.datasets.que_data_loader import KTQueDataset
        ds=KTQueDataset(str(csv),c['data_config']['input_type'],{1,2,3,4},c['data_config']['num_c'],c['data_config']['max_concepts'],mode='test',aug_probs={})
        count=int((ds.dori['smasks'][:,1:]!=-1).sum());expected=int(sum(str(v).split(',').count('1') for v in frame.selectmasks))
        if count!=expected:raise ValueError('Real dataset selected-target count differs')
        views[name]=dict(csv=str(csv),audit=str(ap),csv_sha256=digest(csv),audit_sha256=digest(ap),windows=len(ds),scored_targets=count,real_container_passed=True)
        atomic_json(out/'preparation_progress.json',dict(status='running',completed=list(views)));del ds
    for targets in [64,32,96]:
        frame,audit=build_windows(raw,[1,2,3,4],'boundary',history=targets,seed=42)
        selected={(x['uid'],x['source_qidx']) for x in audit['target_mapping']}
        if selected!=actual:raise ValueError('Boundary target set differs from actual original native CSV')
        save(f'boundary_{targets}',frame,audit)
        control=short_control(frame);save(f'boundary_control_{targets}',control,dict(mode='short-history matched control',native_target_set_equal=True,scored_targets=len(actual),only_real_previous_event=True,base_audit=views[f'boundary_{targets}']['audit']))
        del frame,audit,selected,control
    target_set=None
    for name,mode,history in [('full199','multiscale',199),('history20','multiscale',20),('history50','multiscale',50),('related199','related',199)]:
        frame,audit=build_windows(raw,[1,2,3,4],mode,history=history,seed=42);selected={(x['uid'],x['source_qidx']) for x in audit['target_mapping']}
        if target_set is None:target_set=selected
        elif selected!=target_set:raise ValueError('Multi-view target identities differ')
        save(name,frame,audit);del frame,audit,selected
    atomic_json(marker,dict(passed=True,input_identity=identity,views=views,native_original_targets=len(actual),sampled_target_count=len(target_set),
        related_search_scope='Only last199 real events, no extra-long history advantage',validation_fold_used=False))
    print('Prepared and real-container audited',len(views),'data views',flush=True)


if __name__=='__main__':main()
