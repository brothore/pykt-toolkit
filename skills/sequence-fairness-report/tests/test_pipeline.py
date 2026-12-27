"""End-to-end evidence checks on wholly synthetic predictions."""
import copy
import json
from pathlib import Path
import sys
import subprocess
import os
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from make_demo import make
from fairness_report.inputs import assert_aligned,read_predictions,formal_metric,sha256,load_manifest
from fairness_report.pipeline import build
from fairness_report.render import render
from fairness_report.features import build_features


def test_full_report_resume_and_absent_regressions(tmp_path):
    manifest=make(tmp_path/'inputs');out=tmp_path/'analysis'
    a=build(manifest,out);pair=a['comparisons']['candidate']
    assert pair['balance']['N']==8
    assert pair['balance']['candidate']['macro_auc']==1.
    assert pair['balance']['exploratory_candidate_pass']
    assert pair['balance']['worsened']==0
    assert all(e['delta']>0 for e in pair['examples'])
    evidence=Path(a['analysis_version'])/'candidate_analysis.json';stamp=evidence.stat().st_mtime_ns
    b=build(manifest,out)
    assert b['identity']==a['identity']
    assert evidence.stat().st_mtime_ns==stamp
    text=tmp_path/'report.md';render(b,text)
    assert '{{' not in text.read_text()


def test_changed_predictions_and_formal_file_create_new_versions(tmp_path):
    manifest=make(tmp_path/'inputs');m=json.loads(manifest.read_text());formal=manifest.parent/'all_results.json'
    formal.write_text(json.dumps({'windowauclate_mean':.8}))
    m['trials'][1]['all_results_json']='all_results.json';manifest.write_text(json.dumps(m))
    out=tmp_path/'analysis';a=build(manifest,out)
    old=Path(a['analysis_version']);hashes={p.name:sha256(p) for p in old.iterdir() if p.is_file()}
    pred=manifest.parent/'candidate.tsv';frame=pd.read_csv(pred,sep='\t');frame.loc[0,'late_mean']=.7;frame.to_csv(pred,sep='\t',index=False)
    b=build(manifest,out);assert b['analysis_version']!=a['analysis_version']
    assert all(sha256(old/name)==sha for name,sha in hashes.items())
    formal.write_text(json.dumps({'windowauclate_mean':.9}));c=build(manifest,out)
    assert c['analysis_version']!=b['analysis_version']
    assert c['trials']['candidate']['formal']['windowauclate_mean']==.9
    assert str(formal.resolve()) in c['provenance']


def test_identity_label_and_raw_target_fail_closed(tmp_path):
    path=make(tmp_path);b=read_predictions(tmp_path/'baseline.tsv');c=read_predictions(tmp_path/'candidate.tsv')
    changed=c.copy();changed.loc[0,'late_trues']=1-changed.loc[0,'late_trues']
    with pytest.raises(ValueError,match='labels'):assert_aligned(b,changed)
    with pytest.raises(ValueError,match='identity'):assert_aligned(b,c.iloc[:-1])
    frame=pd.read_csv(tmp_path/'candidate.tsv',sep='\t');frame=frame.iloc[:-1];frame.to_csv(tmp_path/'candidate.tsv',sep='\t',index=False)
    with pytest.raises(ValueError,match='target index'):build(path,tmp_path/'analysis')


def test_missing_semantic_identity_is_disclosed_and_no_formal_alias(tmp_path):
    path=make(tmp_path)
    for name in ['baseline','candidate']:
        pred=tmp_path/(name+'.tsv');frame=pd.read_csv(pred,sep='\t').drop(columns=['questions','concepts']);frame.to_csv(pred,sep='\t',index=False)
    a=build(path,tmp_path/'analysis');render(a,tmp_path/'report.md')
    assert a['comparisons']['candidate']['alignment']['semantic_columns_unavailable']==['questions','concepts']
    assert '身份核验限制' in (tmp_path/'report.md').read_text()
    formal=tmp_path/'results.json';formal.write_text(json.dumps({'window_testauc':.99}))
    assert formal_metric({'model':'synthetic','seed':42,'all_results_json':str(formal)})['windowauclate_mean'] is None
    formal.write_text(json.dumps({'windowauclate_mean':.8,'model':'wrong'}))
    with pytest.raises(ValueError,match='model'):formal_metric({'model':'synthetic','seed':42,'all_results_json':str(formal)})


def test_missing_timestamps_do_not_prevent_other_groups(tmp_path):
    make(tmp_path);raw=pd.read_csv(tmp_path/'raw.csv').drop(columns='timestamps')
    features,thresholds=build_features(raw,[1],[0])
    assert features.mean_log_gap.isna().all()
    assert not features.timestamps_available.any()
    assert thresholds['mean_log_gap'] is None


def test_render_only_rejects_changed_formal_input(tmp_path):
    manifest=make(tmp_path/'inputs');m=json.loads(manifest.read_text())
    formal=manifest.parent/'formal.json';formal.write_text(json.dumps({'windowauclate_mean':.8}))
    m['trials'][1]['all_results_json']='formal.json';manifest.write_text(json.dumps(m))
    out=tmp_path/'analysis';build(manifest,out)
    formal.write_text(json.dumps({'windowauclate_mean':.9}))
    command=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/build_report.py'),
        '--manifest',str(manifest),'--output-dir',str(out),'--report',str(tmp_path/'report.md'),'--render-only']
    result=subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
    assert result.returncode!=0
    assert not (tmp_path/'report.md').exists()


def test_all_decline_has_no_improvement_examples(tmp_path):
    manifest=make(tmp_path/'inputs');m=json.loads(manifest.read_text())
    m['trials'][0]['predictions'],m['trials'][1]['predictions']=m['trials'][1]['predictions'],m['trials'][0]['predictions']
    manifest.write_text(json.dumps(m));a=build(manifest,tmp_path/'analysis')
    pair=a['comparisons']['candidate'];assert pair['balance']['improved']==0
    assert all(e['delta']<0 for e in pair['examples'])


def test_all_student_report_checks_native_window_metric(tmp_path):
    path = make(tmp_path / 'input')
    manifest = json.loads(path.read_text())
    manifest['scope'].update(split='development')
    for key in ('min_targets', 'min_minority'):
        manifest['scope'].pop(key)
    manifest['trials'][1]['all_results_json'] = 'all_results.json'
    path.write_text(json.dumps(manifest))
    native = path.parent / 'all_results.json'
    native.write_text(json.dumps(dict(split='development', windowauclate_mean=.8)))
    with pytest.raises(ValueError, match='round4 pooled AUC'):
        build(path, tmp_path / 'out')
    native.write_text(json.dumps(dict(split='test', windowauclate_mean=1.0)))
    with pytest.raises(ValueError, match='split mismatch'):
        build(path, tmp_path / 'out')
