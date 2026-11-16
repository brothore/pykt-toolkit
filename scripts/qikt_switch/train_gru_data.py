"""Original double-GRU objectives/selection with optional data sampler only."""
import argparse
import copy
import fcntl
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from pykt.utils import set_seed
from pykt.datasets.que_data_loader import KTQueDataset
from evaluate_validation import load_run
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt
from gru_data_recipes import fragment_features,RecipeSampler


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not torch.cuda.is_available():raise RuntimeError('Native GPU training required')
        torch.set_num_threads(2);set_seed(spec.get('seed',42))
        c,paths=load_run(spec['baseline_checkpoint']);c=copy.deepcopy(c);cfg=c['data_config'];cfg['dpath']=str(paths['data_dir'])
        train_folds=spec.get('training_folds',[1,2,3,4]);selection=spec.get('selection_fold',0);evaluation=spec.get('evaluation_fold',0)
        if selection in train_folds or evaluation in train_folds:raise ValueError('Evaluation/selection cannot enter training')
        if spec.get('oof') and (0 in train_folds or selection==0 or evaluation==0 or selection==evaluation):raise ValueError('OOF excludes fold0 and requires independent inner selection')
        c['params'].update(fold=evaluation,seed=spec.get('seed',42),save_dir=str(out),model_name='qikt_mamba',emb_type='attn')
        c['model_config']['version']='gru';c['data_plan']=spec
        atomic_json(out/'config.json',c)
        training=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],set(train_folds),cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
        valid=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],{selection},cfg['num_c'],cfg['max_concepts'],mode='test',aug_probs={})
        batch=32;sampler=None
        if spec.get('recipe','native')!='native':
            import pandas as pd
            f=fragment_features(training,pd.read_csv(paths['raw_path']),train_folds);f.to_csv(out/'training_fragment_features.csv',index=False)
            sampler=RecipeSampler(f,spec['recipe'],spec['strength'],out,spec.get('seed',42))
        train=DataLoader(training,batch_size=batch,sampler=sampler,num_workers=0)
        val=DataLoader(valid,batch_size=batch,num_workers=0)
        factory=importlib.import_module('pykt.models.init_model');factory.device='cuda'
        settings=copy.deepcopy(c['model_config']);lr=float(settings.pop('learning_rate'))
        for k in ['num_q','num_c','max_concepts','emb_type','emb_path','device']:settings.pop(k,None)
        model=factory.init_model('qikt_mamba',settings,cfg,'attn')
        grus=[m for m in model.modules() if isinstance(m,torch.nn.GRU)]
        if len(grus)!=2:raise ValueError('Expected two independent GRU branches')
        if sampler:model._sequence_objective=SimpleNamespace(prepare_epoch=lambda model,loader,epoch,folder:sampler.set_epoch(epoch))
        deps=[Path(__file__),Path(__file__).with_name('gru_data_recipes.py'),a.spec,paths['raw_path'],paths['fragment_path']]
        model.resume_source_dependencies=[str(x.resolve()) for x in deps]
        atomic_json(out/'data_identity.json',dict(spec=spec,source_sha256={str(x):digest(x) for x in deps},
            optimizer='Adam',lr=lr,batch_size=batch,epoch_boundary_resume=True,selection_fold=selection,evaluation_fold=evaluation,pid=os.getpid()))
        os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=evaluation)
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False)
        stats=dict(completed_epochs=state['completed_epochs'],actual_epoch=state['best_epoch'],best_epoch=state['best_epoch'],selected_epoch=state['best_epoch'])
        atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
