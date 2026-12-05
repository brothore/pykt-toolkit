"""Original GRU/selection, all native targets, bounded data interventions."""
import argparse
import copy
import fcntl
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
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt
from gru_data_v2_objective import DenseTargets,install_objective


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args();spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if a.device!='cuda' and not a.preflight_only:raise ValueError('CPU supports acceptance only')
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(2);set_seed(42)
        c,paths=load_run(spec['baseline_checkpoint']);c=copy.deepcopy(c);cfg=c['data_config'];cfg['dpath']=str(paths['data_dir']);c['data_v2']=spec;c['params'].update(save_dir=str(out),fold=0,seed=42);atomic_json(out/'config.json',c)
        make=lambda path,folds,mode:KTQueDataset(str(path),cfg['input_type'],folds,cfg['num_c'],cfg['max_concepts'],mode=mode,aug_probs={})
        native=make(paths['fragment_path'],{1,2,3,4},'train');valid=make(paths['fragment_path'],{0},'test');shared=Path(spec['shared'])
        scores=torch.load(shared/'scores.pt',map_location='cpu',weights_only=True);teacher=torch.load(shared/'teacher.pt',map_location='cpu',weights_only=True)
        chosen=scores['classes'] if spec['mode']=='classes' else scores['prefix'];train=DataLoader(DenseTargets(native,teacher,chosen),batch_size=32,num_workers=0);val=DataLoader(valid,batch_size=32,num_workers=0)
        generator=torch.Generator().manual_seed(4242);train.sampler.generator=generator
        extra=make(spec['view_file'],{1,2,3,4},'train') if spec.get('view_file') else None
        factory=importlib.import_module('pykt.models.init_model');factory.device=a.device;settings=copy.deepcopy(c['model_config']);lr=settings.pop('learning_rate');settings['version']='gru'
        model=factory.init_model('qikt_mamba',settings,cfg,'attn')
        if sum(isinstance(m,torch.nn.GRU) for m in model.modules())!=2:raise ValueError('Expected two independent GRUs')
        install_objective(model,spec['mode'],spec['strength'],spec['anchor'],extra,generator)
        def prepare_epoch(model,loader,epoch,folder):
            model._v2_epoch=epoch;model._v2_step=(epoch-1)*len(loader)
            atomic_json(out/f'exposure_epoch_{epoch:03d}.json',dict(epoch=epoch,native_fragments=len(native),native_updates=len(loader),all_native_targets_preserved=True,extra_updates=sum((model._v2_step+i)%10==0 for i in range(1,len(loader)+1)) if extra is not None else 0,mode=spec['mode'],strength=spec['strength']))
        model._sequence_objective=SimpleNamespace(prepare_epoch=prepare_epoch)
        dependencies=[Path(__file__),Path(__file__).with_name('gru_data_v2_objective.py'),a.spec.resolve(),paths['fragment_path'],shared/'teacher.pt',shared/'scores.pt',shared/'ready.json']
        if extra is not None:dependencies.extend([Path(spec['view_file']),Path(spec['view_audit'])])
        model.resume_source_dependencies=[str(p) for p in dependencies];atomic_json(out/'identity.json',dict(spec=spec,pid=os.getpid(),source_sha256={str(p):digest(p) for p in dependencies},auxiliary_rng='loader.sampler.generator; native sequential order unchanged',resume_granularity='Completed epoch; uncommitted epoch replays'))
        opt=torch.optim.Adam(model.parameters(),lr=float(lr));os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        if a.preflight_only:
            # Exercise the auxiliary branch as well as every weighted head.
            if extra is not None:model._v2_step=8
            for i,batch in enumerate(train):
                model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch);loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite objective/gradients')
                opt.step()
                if i==1:break
            atomic_json(out/'preflight.json',dict(passed=True,scientific_training=False,steps=2,mode=spec['mode'],extra_branch=extra is not None));return
        train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=0)
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False);stats=dict(completed_epochs=state['completed_epochs'],selected_epoch=state['best_epoch'],actual_epoch=state['best_epoch'])
        atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
