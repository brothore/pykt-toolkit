"""Mixture of homogeneous original/view batches; native objectives unchanged."""
import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import math
from pathlib import Path
import os
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader,ConcatDataset,Dataset,Sampler
from pykt.utils import set_seed
from pykt.datasets.que_data_loader import KTQueDataset
from evaluate_validation import load_run
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt


class ScheduledViews(Dataset):
    """Epoch-selected real contexts, or a deterministic static mixture.

    Routing is stateless so native epoch/RNG checkpoint recovery is sufficient.
    Different phases must describe the same ordered real target identities.
    """
    def __init__(self,views,mode,horizon=5):
        if not views or len({len(v) for v in views})!=1:raise ValueError('View target counts differ')
        if mode not in ['progressive','static'] or horizon<1:raise ValueError('Invalid schedule')
        self.views=views;self.mode=mode;self.horizon=horizon;self.epoch=1
    def __len__(self):return len(self.views[0])
    def set_epoch(self,epoch):self.epoch=epoch
    def phase(self,index):
        if self.mode=='progressive':return min(len(self.views)-1,(self.epoch-1)//self.horizon)
        # Cyclic index rotation avoids fixing a target to a single view.
        return (index+self.epoch-1)%len(self.views)
    def __getitem__(self,index):return self.views[self.phase(index)][index]


class ViewBatchSampler(Sampler):
    def __init__(self,original,extra,mix,generator,output,batch=32):
        if original<1 or extra<1 or not 0<=mix<=1:raise ValueError('Invalid mixture')
        self.original=original;self.extra=extra;self.mix=mix;self.generator=generator;self.output=output;self.batch=batch;self.epoch=1
    def __len__(self):return math.ceil(self.original/self.batch)
    def set_epoch(self,e):self.epoch=e
    def __iter__(self):
        batches=[];native=0;views=0
        for start in range(0,self.original,self.batch):
            size=min(self.batch,self.original-start);is_view=bool(torch.rand((),generator=self.generator)<self.mix)
            total=self.extra if is_view else self.original;offset=self.original if is_view else 0
            batches.append((torch.randint(total,(size,),generator=self.generator)+offset).tolist())
            if is_view:views+=size
            else:native+=size
        atomic_json(self.output/f'view_epoch_{self.epoch:03d}.json',dict(original_samples=native,view_samples=views,batches=len(batches),homogeneous_batches=True,draw_sha256=hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
            limitation='Fixed update/sample budget, not equal scored-token budget; one-target views are not diluted inside native multi-target batches'))
        yield from batches


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args();spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if a.device!='cuda' and not a.preflight_only:raise ValueError('CPU only supports preflight')
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(2);set_seed(42)
        c,paths=load_run(spec['baseline_checkpoint']);c=copy.deepcopy(c);cfg=c['data_config'];cfg['dpath']=str(paths['data_dir']);c['data_views']=spec;c['params'].update(fold=0,seed=42,save_dir=str(out));atomic_json(out/'config.json',c)
        make=lambda path,folds,mode:KTQueDataset(str(path),cfg['input_type'],folds,cfg['num_c'],cfg['max_concepts'],mode=mode,aug_probs={})
        native=make(paths['fragment_path'],{1,2,3,4},'train');extra=make(spec['view_file'],{1,2,3,4},'train');valid=make(paths['fragment_path'],{0},'test')
        schedule=spec.get('view_schedule')
        if schedule:
            variants=[make(v['csv'],{1,2,3,4},'train') for v in schedule['views']]
            extra=ScheduledViews(variants,schedule['mode'],schedule['horizon'])
        gen=torch.Generator().manual_seed(42);batcher=ViewBatchSampler(len(native),len(extra),spec['mix'],gen,out)
        train=DataLoader(ConcatDataset([native,extra]),batch_sampler=batcher,generator=gen,num_workers=0);val=DataLoader(valid,batch_size=32,num_workers=0)
        factory=importlib.import_module('pykt.models.init_model');factory.device=a.device;settings=copy.deepcopy(c['model_config']);lr=settings.pop('learning_rate');settings['version']='gru'
        model=factory.init_model('qikt_mamba',settings,cfg,'attn')
        def prepare_epoch(model,loader,epoch,folder):
            batcher.set_epoch(epoch)
            if schedule:
                extra.set_epoch(epoch)
                atomic_json(out/f'schedule_epoch_{epoch:03d}.json',dict(epoch=epoch,mode=schedule['mode'],horizon=schedule['horizon'],phase=extra.phase(0) if schedule['mode']=='progressive' else 'cyclic_static_mixture'))
        model._sequence_objective=SimpleNamespace(prepare_epoch=prepare_epoch)
        model.resume_source_dependencies=[str(Path(__file__)),str(a.spec.resolve()),spec['view_file'],spec['view_audit'],str(paths['fragment_path'])]
        if schedule:
            for v in schedule['views']:model.resume_source_dependencies.extend([v['csv'],v['audit']])
        atomic_json(out/'view_identity.json',dict(spec=spec,input_sha256={str(p):digest(Path(p)) for p in model.resume_source_dependencies},sampling_rng='DataLoader.generator shared with batch_sampler; stored by native resumable trainer'))
        opt=torch.optim.Adam(model.parameters(),lr=float(lr));os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        if a.preflight_only:
            # Force the new view branch rather than hoping a 10% mixture draws
            # it in two steps. This does not save a scientific training model.
            for index,batch in enumerate(DataLoader(extra,batch_size=32,num_workers=0)):
                model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch);loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite view mixture gradients')
                opt.step()
                if index==1:break
            atomic_json(out/'preflight.json',dict(passed=True,scientific_training=False,steps=2,original_windows=len(native),view_windows=len(extra)));return
        train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=0)
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False);stats=dict(completed_epochs=state['completed_epochs'],actual_epoch=state['best_epoch'],best_epoch=state['best_epoch'],selected_epoch=state['best_epoch'])
        atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
