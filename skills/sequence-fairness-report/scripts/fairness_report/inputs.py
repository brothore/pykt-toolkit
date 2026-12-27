"""Manifest validation, prediction identity checks and portable provenance."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
    os.replace(tmp,path)


def resolve(base,path):
    value=Path(path)
    return value.resolve() if value.is_absolute() else (Path(base)/value).resolve()


def load_manifest(path):
    path=Path(path).resolve();m=json.loads(path.read_text());base=path.parent
    for key in ['title','scope','trials','sections','raw_sequences','train_folds','eval_folds']:
        if key not in m:raise ValueError(f'Manifest missing {key}')
    scope=m['scope']
    scope.setdefault('min_targets',2)
    scope.setdefault('min_minority',1)
    if m.get('candidate_rule','dispersion') not in ['dispersion','weak20']:raise ValueError('Unknown candidate rule')
    for key in ['dataset','fold','split','evaluation_unit','context','min_targets','min_minority']:
        if key not in scope:raise ValueError(f'Scope missing {key}')
    if scope['split'] not in ['development','formal_test','diagnostic']:
        raise ValueError('split must explicitly distinguish development/formal_test/diagnostic')
    if scope['min_targets']<2 or scope['min_minority']<1:raise ValueError('Invalid primary cohort')
    if scope.get('ddof',0)!=0:raise ValueError('This report uses ddof=0')
    if set(m['train_folds']) & set(m['eval_folds']):raise ValueError('Training/evaluation folds overlap')
    ids=[t['id'] for t in m['trials']]
    if len(ids)!=len(set(ids)) or not ids:raise ValueError('Unique nonempty trial IDs required')
    for trial in m['trials']:
        if not trial['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in trial['id']):
            raise ValueError('Trial IDs must be safe path components')
        for key in ['description','model','seed','epochs','selected_epoch','family','predictions']:
            if key not in trial:raise ValueError(f'{trial["id"]}: missing {key}; explicitly use null for unavailable metadata')
        trial['predictions']=str(resolve(base,trial['predictions']))
        if trial.get('all_results_json'):trial['all_results_json']=str(resolve(base,trial['all_results_json']))
        trial['evidence_files']=[str(resolve(base,p)) for p in trial.get('evidence_files',[])]
    comparisons=[]
    lookup={t['id']:t for t in m['trials']}
    for section in m['sections']:
        if section['baseline'] not in ids:raise ValueError('Section baseline not found')
        if section['baseline'] not in section['trials']:raise ValueError('Baseline must appear alongside its candidates')
        if any(i not in ids for i in section['trials']):raise ValueError('Unknown trial in section')
        baseline_scope={**scope,**lookup[section['baseline']].get('scope',{})}
        for tid in section['trials']:
            current={**scope,**lookup[tid].get('scope',{})}
            for field in ['dataset','fold','split','evaluation_unit','context','target_keys']:
                if baseline_scope.get(field)!=current.get(field):raise ValueError(f'Incompatible {field} in one table; separate evaluation scopes into sections')
        section.setdefault('comparisons',[{'id':i,'baseline':section['baseline'],'candidate':i}
            for i in section['trials'] if i!=section['baseline']])
        for comparison in section['comparisons']:
            if 'qualified_candidate' in comparison and not isinstance(comparison['qualified_candidate'],bool):raise ValueError('qualified_candidate must be a Boolean')
            if comparison['baseline'] not in section['trials'] or comparison['candidate'] not in section['trials']:
                raise ValueError('Comparison trials must belong to the section')
            if comparison['baseline']==comparison['candidate']:raise ValueError('Self comparison is not a candidate')
            cid=comparison['id']
            if not cid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in cid):raise ValueError('Unsafe comparison ID')
            comparisons.append(cid)
    if len(comparisons)!=len(set(comparisons)):raise ValueError('Comparison IDs must be globally unique')
    m['raw_sequences']=str(resolve(base,m['raw_sequences']))
    m['_manifest_path']=str(path)
    return m


def read_predictions(path,keys=('orirow','qidx')):
    df=pd.read_csv(path,sep='\t',dtype={k:'string' for k in [*keys,'questions','concepts']})
    needed=[*keys,'orirow','late_trues','late_mean']
    if any(k not in df for k in needed):raise ValueError(f'{path}: missing prediction columns {needed}')
    if not len(df) or df[needed].isna().any().any():raise ValueError(f'{path}: empty or missing predictions/IDs')
    if df.duplicated(list(keys)).any():raise ValueError(f'{path}: duplicate target identities')
    y=pd.to_numeric(df.late_trues,errors='raise').to_numpy(dtype=float)
    p=pd.to_numeric(df.late_mean,errors='raise').to_numpy(dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(y).all() or not np.isin(y,[0,1]).all() or (p<0).any() or (p>1).any():
        raise ValueError(f'{path}: invalid labels or probabilities')
    df['late_trues']=y.astype(int);df['late_mean']=p;df['orirow']=df.orirow.astype(str)
    return df.sort_values(list(keys),kind='stable').reset_index(drop=True)


def assert_aligned(b,c,keys=('orirow','qidx')):
    if len(b)!=len(c) or not b[list(keys)].astype(str).equals(c[list(keys)].astype(str)):
        raise ValueError('Target identity mismatch; do not intersect/drop unmatched targets')
    if not np.array_equal(b.late_trues.to_numpy(),c.late_trues.to_numpy()):raise ValueError('Target labels differ')
    checked=[];missing=[]
    for key in ['questions','concepts']:
        if (key in b)!=(key in c):raise ValueError(f'Identity metadata missing from one arm: {key}')
        if key in b:
            if b[key].isna().any() or c[key].isna().any():raise ValueError(f'Missing {key} identity')
            canon=lambda x:','.join(sorted(str(x).replace('_',',').split(',')))
            if not b[key].map(canon).equals(c[key].map(canon)):raise ValueError(f'Target {key} differ')
            checked.append(key)
        else:missing.append(key)
    return dict(target_keys=list(keys),labels_identical=True,semantic_columns_checked=checked,semantic_columns_unavailable=missing)


def formal_metric(trial,scope=None):
    path=trial.get('all_results_json')
    if not path:return dict(windowauclate_mean=None,status='未提供正式all_results.json')
    result=json.loads(Path(path).read_text());value=result.get('windowauclate_mean')
    if value is None:return dict(windowauclate_mean=None,status='字段缺失或null',path=path,sha256=sha256(path))
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid formal windowauclate_mean')
    expected={'model':trial['model'],'seed':trial['seed']}
    if scope:expected.update(dataset=scope['dataset'],fold=scope['fold'])
    checked=[];unknown=[]
    for name,aliases in [('model',['model','model_name']),('seed',['seed']),('dataset',['dataset','dataset_name']),('fold',['fold'])]:
        values=[result[k] for k in aliases if k in result and result[k] is not None]
        if not values:unknown.append(name);continue
        if name in expected and expected[name] is not None and any(str(v)!=str(expected[name]) for v in values):raise ValueError(f'Formal result {name} differs from trial metadata')
        checked.append(name)
    return dict(windowauclate_mean=float(value),status='读取原始同名字段，未由其他指标替代',path=path,sha256=sha256(path),metadata_checked=checked,metadata_unavailable=unknown,split=result.get('split'))


def validate_raw_targets(frame,raw,eval_folds):
    """Independently check question IDs, target indices, KCs and labels."""
    raw=raw[raw.fold.isin(eval_folds)].copy();raw['orirow']=raw.uid.astype(str)
    if not raw.orirow.is_unique:raise ValueError('Raw UID is not unique')
    lookup=raw.set_index('orirow');observed=set(frame.orirow);expected=set(lookup.index)
    # Raw sequences with no predicted target are excluded, not silently lost.
    expected={uid for uid in expected if len(str(lookup.loc[uid,'responses']).split(','))>1}
    if observed!=expected:raise ValueError('Prediction/raw sequence coverage differs')
    for uid,g in frame.groupby('orirow',sort=False):
        row=lookup.loc[uid];ys=np.fromstring(str(row.responses),sep=',',dtype=int)
        idx=pd.to_numeric(g.qidx,errors='raise').to_numpy()
        if not np.isfinite(idx).all() or not np.equal(idx,np.floor(idx)).all():raise ValueError('Noninteger target index')
        idx=idx.astype(int);order=np.argsort(idx);idx=idx[order];g=g.iloc[order]
        if not np.array_equal(idx,np.arange(1,len(ys))):raise ValueError(f'{uid}: missing/repeated target index')
        if not np.array_equal(g.late_trues.to_numpy(),ys[idx]):raise ValueError(f'{uid}: raw response differs')
        if 'questions' in g:
            qs=str(row.questions).split(',')
            if any(set(str(value).split(','))!={qs[i]} for i,value in zip(idx,g.questions)):raise ValueError(f'{uid}: raw question differs')
        if 'concepts' in g:
            cs=[sorted(v.split('_')) for v in str(row.concepts).split(',')]
            if any(sorted(str(value).split(','))!=cs[i] for i,value in zip(idx,g.concepts)):raise ValueError(f'{uid}: raw KCs differ')
    return dict(passed=True,scope='all target IDs, coverage and raw labels; available question/KC identities',sequences=len(observed),events=len(frame),
        identity_columns_checked=[k for k in ['questions','concepts'] if k in frame],identity_columns_unavailable=[k for k in ['questions','concepts'] if k not in frame])
