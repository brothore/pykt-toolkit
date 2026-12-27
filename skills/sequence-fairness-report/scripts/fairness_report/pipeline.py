"""Resumable comparison analysis; immutable inputs, per-pair cached outputs."""
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
import pandas as pd
from .inputs import load_manifest,read_predictions,assert_aligned,formal_metric,sha256,atomic_json,validate_raw_targets
from .metrics import sequence_table,overall,compare_sequences
from .features import build_features,group_masks


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def build(manifest_path,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.analysis.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=load_manifest(manifest_path);scope=manifest['scope'];options=manifest.get('analysis',{})
    code={str(p.relative_to(Path(__file__).parent)):sha256(p) for p in Path(__file__).parent.glob('*.py')}
    input_hashes={manifest['raw_sequences']:sha256(manifest['raw_sequences'])}
    for trial in manifest['trials']:
        paths=[trial['predictions'],*trial.get('evidence_files',[])]
        if trial.get('all_results_json'):paths.append(trial['all_results_json'])
        for path in paths:input_hashes[path]=sha256(path)
    identity=dict(manifest=sha256(manifest_path),raw=input_hashes[manifest['raw_sequences']],inputs=input_hashes,code=code)
    key=fingerprint(identity);work=out/'versions'/key[:16];work.mkdir(parents=True,exist_ok=True)
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    handlers={s:signal.signal(s,stop) for s in [signal.SIGTERM,signal.SIGINT]}
    progress=dict(status='running',identity=identity,version_dir=str(work),completed_trials=[],completed_comparisons=[],started=time.time())
    atomic_json(out/'progress.json',progress)
    try:
        if (work/'analysis.json').exists():
            cached=json.loads((work/'analysis.json').read_text())
            if cached['identity']!=identity:raise ValueError('Completed analysis identity differs')
            atomic_json(out/'analysis.json',cached)
            progress.update(status='completed',reused_completed_analysis=True,ended=time.time())
            atomic_json(out/'progress.json',progress)
            return cached
        raw=pd.read_csv(manifest['raw_sequences'],dtype={'uid':'string'})
        features,thresholds=build_features(raw,manifest['train_folds'],manifest['eval_folds'],
            rare_quantile=options.get('rare_quantile',.25),feature_quantile=options.get('feature_quantile',.75))
        features.index=features.index.astype(str);features.to_csv(work/'sequence_features.csv',float_format='%.17g')
        args=dict(min_targets=scope['min_targets'],min_minority=scope['min_minority'])
        trials={};sequences={};provenance=dict(input_hashes)
        for spec in manifest['trials']:
            path=spec['predictions'];trial_scope={**scope,**spec.get('scope',{})}
            keys=trial_scope.get('target_keys',['orirow','qidx'])
            frame=read_predictions(path,keys)
            if trial_scope['evaluation_unit']=='question' and (args['min_targets'],args['min_minority'])==(2,1):
                frame['late_mean'] = [round(float(p), 4) for p in frame.late_mean]
            metrics=overall(frame,**args);seq=sequence_table(frame);seq.index=seq.index.astype(str)
            if not set(seq.index).issubset(features.index):raise ValueError(f'{spec["id"]}: raw sequence features missing')
            raw_audit=validate_raw_targets(frame,raw,manifest['eval_folds']) if trial_scope['evaluation_unit']=='question' and trial_scope.get('target_policy','exclude_first')=='exclude_first' else dict(passed=None,scope='Raw question-target alignment not applicable to this declared granularity/policy')
            for field,value in spec.get('expected_metrics',{}).items():
                if field not in metrics or abs(metrics[field]-value)>1e-12:raise ValueError(f'{spec["id"]}: recomputed {field} differs from supplied result')
            for evidence in spec.get('evidence_files',[]):provenance[evidence]=sha256(evidence)
            provenance[path]=sha256(path)
            trials[spec['id']]=dict(spec=spec,metrics=metrics,formal=formal_metric(spec,trial_scope),raw_alignment=raw_audit,predictions_sha256=provenance[path])
            formal = trials[spec['id']]['formal']
            if (trial_scope['evaluation_unit']=='question' and (args['min_targets'],args['min_minority'])==(2,1)
                    and trial_scope['split'] in ('development','formal_test')
                    and formal['windowauclate_mean'] is not None):
                if formal.get('split') in ('test','formal_test','development'):
                    if (formal['split']=='development') != (trial_scope['split']=='development'):
                        raise ValueError(f"{spec['id']}: windowauclate_mean split mismatch")
                if abs(metrics['pooled_auc'] - formal['windowauclate_mean']) > 1e-12:
                    raise ValueError(f"{spec['id']}: round4 pooled AUC differs from windowauclate_mean")
            sequences[spec['id']]=seq;seq.to_csv(work/f'{spec["id"]}_sequence_auc.csv',float_format='%.17g')
            progress['completed_trials'].append(spec['id']);atomic_json(out/'progress.json',progress)
            if stopping:progress['status']='stopped';atomic_json(out/'progress.json',progress);return None
        pairs={}
        for section in manifest['sections']:
            for comparison in section['comparisons']:
                cid=comparison['id'];b=trials[comparison['baseline']];c=trials[comparison['candidate']]
                for field in ['dataset','fold','split','evaluation_unit','context','target_keys']:
                    if {**scope,**b['spec'].get('scope',{})}.get(field)!={**scope,**c['spec'].get('scope',{})}.get(field):
                        raise ValueError(f'{cid}: incompatible {field}; split into separate matched comparisons')
                if b['spec']['seed']!=c['spec']['seed'] and not comparison.get('allow_seed_difference',False):raise ValueError(f'{cid}: different seeds; explicitly declare nonmatched seeds')
                stamp=fingerprint(dict(identity=identity,comparison=comparison,baseline=b['predictions_sha256'],candidate=c['predictions_sha256'],options=options))
                path=work/f'{cid}_analysis.json'
                if path.exists():
                    pair=json.loads(path.read_text())
                    if pair['cache_identity']!=stamp:raise ValueError('Comparison cache identity changed')
                else:
                    bs=sequences[comparison['baseline']];cs=sequences[comparison['candidate']]
                    keys={**scope,**b['spec'].get('scope',{})}.get('target_keys',['orirow','qidx'])
                    aligned=assert_aligned(read_predictions(b['spec']['predictions'],keys),read_predictions(c['spec']['predictions'],keys),keys)
                    balance=compare_sequences(bs,cs,**args,bootstrap=options.get('bootstrap',500),seed=options.get('bootstrap_seed',42))
                    pooled=c['metrics']['pooled_auc']-b['metrics']['pooled_auc'];balance['deltas']['pooled_auc']=pooled
                    balance['checks']['pooled_preserved']=pooled>=0
                    if manifest.get('candidate_rule','dispersion')=='weak20':
                        d=balance['deltas']
                        balance['checks']=dict(fixed_weak20_improved=d['fixed_baseline_bottom20_mean']>1e-12,
                            own_tail20_improved=d['own_bottom20_mean']>1e-12,pooled_preserved=pooled>=0,
                            macro_preserved=d['macro_auc']>=0,strong_preserved=d['fixed_baseline_top25_mean']>=0,
                            dispersion_not_both_worse=not(d['std_ddof0']>0 and d['range']>0))
                    if 'qualified_candidate' in comparison:balance['checks']['matched_control_passed']=bool(comparison['qualified_candidate'])
                    balance['exploratory_candidate_pass']=bool(all(balance['checks'].values()))
                    balance['strict_goal_pass']=balance['exploratory_candidate_pass'] and balance['strict_no_decline']
                    primary=bs[(bs.n>=args['min_targets'])&(bs.minority>=args['min_minority'])]
                    z=primary[['n','minority','auc']].rename(columns={'auc':'baseline_auc'}).join(cs.auc.rename('candidate_auc'),validate='one_to_one').join(features,validate='one_to_one')
                    z['delta']=z.candidate_auc-z.baseline_auc;z.to_csv(work/f'{cid}_paired_features.csv',float_format='%.17g')
                    groups=[]
                    for name,mask in group_masks(z,thresholds).items():
                        sub=z.loc[mask];n=len(sub)
                        if not n:groups.append(dict(name=name,N=0,small=True));continue
                        av=sub.baseline_auc.to_numpy();cv=sub.candidate_auc.to_numpy();d=cv-av
                        groups.append(dict(name=name,N=n,small=n<options.get('min_group_n',30),baseline_mean=float(av.mean()),candidate_mean=float(cv.mean()),
                            delta_mean=float(d.mean()),baseline_std=float(av.std(ddof=0)),candidate_std=float(cv.std(ddof=0)),
                            baseline_range=float(np.ptp(av)),candidate_range=float(np.ptp(cv)),improved=int((d>1e-12).sum()),declined=int((d< -1e-12).sum()),tied=int((np.abs(d)<=1e-12).sum())))
                    examples=[]
                    for label,sub in [('提升最多（事后挑选）',z[z.delta>1e-12].sort_values(['delta'],ascending=False,kind='stable').head(options.get('top_k',5))),
                                      ('退化最多（事后挑选）',z[z.delta< -1e-12].sort_values(['delta'],kind='stable').head(options.get('bottom_k',3)))]:
                        for uid,row in sub.iterrows():
                            example=dict(type=label,orirow=str(uid))
                            for k,v in row.items():example[k]=None if pd.isna(v) else int(v) if k in ['n','minority','question_targets','distinct_kcs'] else float(v)
                            examples.append(example)
                    endpoints=[]
                    for label,values,source in [('基线最低',z.baseline_auc.min(),'baseline_auc'),('基线最高',z.baseline_auc.max(),'baseline_auc'),('当前最低',z.candidate_auc.min(),'candidate_auc'),('当前最高',z.candidate_auc.max(),'candidate_auc')]:
                        for uid,row in z[z[source]==values].iterrows():endpoints.append(dict(type=label,orirow=str(uid),baseline_auc=float(row.baseline_auc),candidate_auc=float(row.candidate_auc),delta=float(row.delta)))
                    pair=dict(cache_identity=stamp,comparison=comparison,balance=balance,groups=groups,examples=examples,endpoints=endpoints,alignment=aligned)
                    atomic_json(path,pair)
                pairs[cid]=pair;progress['completed_comparisons'].append(cid);atomic_json(out/'progress.json',progress)
                print('Analyzed',cid,flush=True)
                if stopping:progress['status']='stopped';atomic_json(out/'progress.json',progress);return None
        for p,sha in provenance.items():
            if sha256(p)!=sha:raise ValueError(f'Input changed while reporting: {p}')
        for p in Path(__file__).parent.glob('*.py'):
            if sha256(p)!=code[str(p.relative_to(Path(__file__).parent))]:raise ValueError('Analysis code changed while reporting')
        result=dict(schema_version=1,manifest=manifest,trials=trials,comparisons=pairs,thresholds=thresholds,feature_coverage=dict(evaluation_sequences=len(features)),
            provenance=provenance,identity=identity,analysis_version=str(work),created=time.time())
        atomic_json(work/'analysis.json',result);atomic_json(out/'analysis.json',result)
        progress.update(status='completed',ended=time.time(),analysis=str(work/'analysis.json'));atomic_json(out/'progress.json',progress)
        return result
    except BaseException as e:
        progress.update(status='failed',error=repr(e),ended=time.time());atomic_json(out/'progress.json',progress);raise
    finally:
        for s,h in handlers.items():signal.signal(s,h)
        lock.close()
