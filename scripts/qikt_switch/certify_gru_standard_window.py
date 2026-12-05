"""One B0 native evaluate_question pass to certify reuse of old raw scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from pykt.models import evaluate_question
from evaluate_window import QuestionWindows
from evaluate_validation import load_run,load_saved_model
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());out=root/'standard_baseline';out.mkdir(exist_ok=True);done=out/'certification.json'
    if done.exists():return
    config,paths=load_run(plan['baseline_checkpoint']);raw=pd.read_csv(paths['raw_path']);raw=raw[raw.fold==0];ds=QuestionWindows(raw,200,config['data_config']['max_concepts']);model=load_saved_model(config,paths,device='cuda')
    aucs,accs=evaluate_question(model,DataLoader(ds,batch_size=32,num_workers=0),'qikt_mamba',save_path=str(out/'window_predictions.tsv'))
    old=pd.read_csv(plan['baseline_predictions'],sep='\t',dtype={'questions':str,'concepts':str}).sort_values(['orirow','qidx']).reset_index(drop=True);new=pd.read_csv(out/'window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str}).sort_values(['orirow','qidx']).reset_index(drop=True)
    if not old[['orirow','qidx','late_trues']].equals(new[['orirow','qidx','late_trues']]):raise ValueError('Native B0 targets or labels differ')
    if len(old)!=len(new) or not np.allclose(old.late_mean,new.raw_prediction,atol=1e-7,rtol=0):raise ValueError('Native/raw window scores differ; do not reuse old predictions')
    sources=[Path(__file__),Path('pykt/models/qikt_question_evaluation.py'),Path('pykt/models/evaluate_model.py'),Path('scripts/qikt_switch/evaluate_window.py')]
    result=dict(windowauclate_mean=aucs['late_mean'],windowacclate_mean=accs['late_mean'],split='development',source='validation',dataset='nips_task34',fold=0,seed=42,model='qikt_mamba',version='gru',completed_epochs=27,selected_epoch=17,
        provenance='Native evaluate_question joint-QIKT extension; original-question windows; singleton mean rounded to4, no KC label expansion',formal_test_evaluated=False)
    atomic_json(out/'all_results.json',result);atomic_json(done,dict(passed=True,targets=len(old),maximum_raw_score_difference=float(np.max(np.abs(old.late_mean-new.raw_prediction))),old_predictions_sha256=digest(Path(plan['baseline_predictions'])),new_predictions_sha256=digest(out/'window_predictions.tsv'),sources={str(p):digest(p) for p in sources},
        boundary='Verifies complete B0 inference and native mean rule; native preprocessing sample audit is separate, formal test untouched'))


if __name__=='__main__':main()
