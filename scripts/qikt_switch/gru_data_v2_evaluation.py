"""Reuse window scores under the certified native singleton-mean rule."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pykt.models.qikt_question_evaluation import singleton_mean
from audit_inputs import sequence_metrics
from prediction_progress import atomic_json,digest


def canonicalize(predictions,destination,root,epochs,selected,*,seed=42):
    root=Path(root);destination=Path(destination);predictions=Path(predictions);certificate=root/'standard_baseline/certification.json'
    if not certificate.exists() or not json.loads(certificate.read_text())['passed']:raise ValueError('Native B0 standard-window certification required')
    destination.mkdir(exist_ok=True);marker=destination/'conversion_identity.json';identity=dict(predictions_sha256=digest(predictions),certificate_sha256=digest(certificate),source_sha256=digest(Path(__file__)),native_mean_sha256=digest(Path('pykt/models/qikt_question_evaluation.py')))
    if seed != 42:identity['seed']=seed
    if marker.exists():
        if json.loads(marker.read_text())!=identity:raise ValueError('Existing standard conversion identity changed')
        return json.loads((destination/'validation_window_results.json').read_text())
    frame=pd.read_csv(predictions,sep='\t',dtype={'questions':str,'concepts':str})
    if frame.duplicated(['orirow','qidx']).any() or not np.isin(frame.late_trues,[0,1]).all() or not np.isfinite(frame.late_mean).all() or not frame.late_mean.between(0,1).all():raise ValueError('Invalid raw window prediction identity/values')
    raw_auc=float(roc_auc_score(frame.late_trues,frame.late_mean));frame['late_mean']=singleton_mean(frame.late_mean)
    auc=float(roc_auc_score(frame.late_trues,frame.late_mean));cohorts,sequences=sequence_metrics(frame)
    frame.to_csv(destination/'window_predictions.tsv',sep='\t',index=False,float_format='%.17g');sequences.to_csv(destination/'orirow_auc.csv',index=False)
    result=dict(dataset='nips_task34',model='qikt_mamba',version='gru',fold=0,seed=seed,completed_epochs=epochs,selected_epoch=selected,windowauclate_mean=auc,
        validation_window_auc=auc,raw_validation_window_auc=raw_auc,split='development',source='validation',cohorts=cohorts,events=len(frame),
        metric_provenance='Certified native evaluate_question joint-QIKT singleton late_mean rule; Python round4; existing causal raw scores reused, not scalar metric renamed',
        formal_test_evaluated=False,raw_predictions_sha256=identity['predictions_sha256'])
    atomic_json(destination/'all_results.json',result);atomic_json(destination/'validation_window_results.json',result);atomic_json(marker,identity)
    return result
