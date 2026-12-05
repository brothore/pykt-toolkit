"""Dual GRU with original native data order and checkpointed pair sampler."""
import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.utils import set_seed
from evaluate_validation import load_run
from gru_data_v2_objective import DenseTargets,install_objective
from gru_uid_pair_objective import install_uid_pairs
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args();spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if a.device!='cuda' and not a.preflight_only:raise ValueError('CPU supports acceptance only')
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(2);set_seed(42)
        config,paths=load_run(spec['baseline_checkpoint']);config=copy.deepcopy(config);cfg=config['data_config'];cfg['dpath']=str(paths['data_dir']);config['data_uid_pairs']=spec;config['params'].update(fold=0,seed=42,save_dir=str(out));atomic_json(out/'config.json',config)
        make=lambda folds:KTQueDataset(str(paths['fragment_path']),cfg['input_type'],folds,cfg['num_c'],cfg['max_concepts'],mode='train' if 0 not in folds else 'test',aug_probs={})
        native=make({1,2,3,4});valid=make({0});shared=Path(spec['shared']);teacher=torch.load(shared/'teacher.pt',map_location='cpu',weights_only=True)
        train=DataLoader(DenseTargets(native,teacher,torch.zeros_like(teacher)),batch_size=32,num_workers=0);val=DataLoader(valid,batch_size=32,num_workers=0);generator=torch.Generator().manual_seed(6242);train.sampler.generator=generator
        factory=importlib.import_module('pykt.models.init_model');factory.device=a.device;settings=copy.deepcopy(config['model_config']);lr=settings.pop('learning_rate');settings['version']='gru';model=factory.init_model('qikt_mamba',settings,cfg,'attn')
        if sum(isinstance(m,torch.nn.GRU) for m in model.modules())!=2:raise ValueError('Expected two independent GRUs')
        install_objective(model,'anchor',0,.02);install_uid_pairs(model,spec['mode'],spec['strength'],generator,spec['keep'])
        def save_stats(epoch):
            s=model._pair_stats.copy();steps=max(s['steps'],1);s.update(epoch=epoch,mean_base_loss=s['base_loss']/steps,mean_pair_loss=s['pair_loss']/steps,mean_weighted_pair_loss=s['weighted_pair_loss']/steps,cross_pair_fraction=s['cross_pairs']/max(s['pairs'],1),pair_rng_sha256=hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest(),all_native_targets_preserved=True)
            atomic_json(out/f'pair_epoch_{epoch:03d}.json',s)
        current=[0]
        def prepare_epoch(model,loader,epoch,folder):
            if current[0]:save_stats(current[0])
            current[0]=epoch;model._pair_stats=dict(steps=0,base_loss=0.,pair_loss=0.,weighted_pair_loss=0.,pairs=0,cross_pairs=0,eligible_UIDs=0)
        model._sequence_objective=SimpleNamespace(prepare_epoch=prepare_epoch)
        dependencies=[Path(__file__),Path(__file__).with_name('gru_uid_pair_objective.py'),Path(__file__).with_name('gru_data_v2_objective.py'),a.spec.resolve(),paths['fragment_path'],shared/'teacher.pt',shared/'ready.json']
        model.resume_source_dependencies=[str(p) for p in dependencies];atomic_json(out/'identity.json',dict(spec=spec,pid=os.getpid(),source_sha256={str(p):digest(p) for p in dependencies},native_order_unchanged=True,pair_rng='loader.sampler.generator',resume_granularity='Completed epoch'))
        opt=torch.optim.Adam(model.parameters(),lr=float(lr));os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        if a.preflight_only:
            for i,batch in enumerate(train):
                model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch);loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite pair objective/gradients')
                opt.step()
                if i==1:break
            atomic_json(out/'preflight.json',dict(passed=True,scientific_training=False,mode=spec['mode'],pair_stats=model._pair_stats));return
        try:train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=0)
        finally:
            if current[0]:save_stats(current[0])
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False);stats=dict(completed_epochs=state['completed_epochs'],selected_epoch=state['best_epoch'],actual_epoch=state['best_epoch']);atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
