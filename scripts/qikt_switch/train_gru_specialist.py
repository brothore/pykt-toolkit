"""Warm-start weak expert and real-data distillation; original GRU unchanged."""
import argparse
import copy
import fcntl
import importlib
import json
from pathlib import Path
import types
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader,Dataset,WeightedRandomSampler
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.utils import set_seed
from evaluate_validation import load_run,load_saved_model
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt,rng_state,restore_rng,atomic_save


class SoftDataset(Dataset):
    def __init__(self,dataset,soft):self.dataset=dataset;self.soft=soft;self.dori=dataset.dori
    def __len__(self):return len(self.dataset)
    def __getitem__(self,i):return {**self.dataset[i],'_soft_target':self.soft[i]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args();spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if a.device!='cuda' and not a.preflight_only:raise ValueError('CPU is scoped to preflight, not scientific training')
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(2);set_seed(42)
        c,paths=load_run(spec['baseline_checkpoint']);c=copy.deepcopy(c);cfg=c['data_config'];cfg['dpath']=str(paths['data_dir'])
        weak_path=Path(spec['weak_uids']);weak=set(json.loads(weak_path.read_text())['weak_uids']);c['data_specialist']=spec
        c['params'].update(fold=0,seed=42,save_dir=str(out));atomic_json(out/'config.json',c)
        native=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
        valid=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],{0},cfg['num_c'],cfg['max_concepts'],mode='test',aug_probs={})
        uid=torch.as_tensor(native.dori['uid'],dtype=torch.long);flag=torch.tensor([int(u) in weak for u in uid],dtype=torch.bool)
        if not flag.any() or flag.all():raise ValueError('Need nonempty weak and ordinary training groups')
        mix=float(spec.get('expert_fraction',0));n=len(native)
        if not 0<=mix<=1:raise ValueError('Invalid expert fraction')
        weights=(1-mix)*torch.ones(n,dtype=torch.double)/n+mix*flag.double()/flag.sum()
        generator=torch.Generator().manual_seed(42);sampler=WeightedRandomSampler(weights,n,replacement=True,generator=generator)
        train=DataLoader(native,batch_size=32,sampler=sampler,num_workers=0);val=DataLoader(valid,batch_size=32,num_workers=0)
        model=load_saved_model(c,paths,device=a.device);model.resume_source_dependencies=[str(Path(__file__)),str(a.spec.resolve()),str(weak_path.resolve()),str(paths['checkpoint_path']),str(paths['fragment_path'])]
        kd=float(spec.get('distill_weight',0))
        if kd:
            teacher_dir=Path(spec['expert_checkpoint']);tc,tp=load_run(teacher_dir);model.resume_source_dependencies.extend([str(tp['checkpoint_path']),str(teacher_dir/'config.json')])
            preserved=rng_state(train);soft_path=out/'soft_targets.pt'
            soft_identity={str(p):digest(Path(p)) for p in [paths['checkpoint_path'],tp['checkpoint_path'],weak_path,paths['fragment_path']]}
            if soft_path.exists():
                if not (out/'soft_identity.json').exists() or json.loads((out/'soft_identity.json').read_text())!=soft_identity:raise ValueError('Soft-target cache identity differs')
                if not (out/'soft_sha256.json').exists() or json.loads((out/'soft_sha256.json').read_text())['sha256']!=digest(soft_path):raise ValueError('Soft-target cache content changed')
                soft=torch.load(soft_path,map_location='cpu',weights_only=True)
            else:
                expert=load_saved_model(tc,tp,device=a.device);expert.model.eval();model.model.eval();values=[];offset=0
                with torch.no_grad():
                    for batch in DataLoader(native,batch_size=32,num_workers=0):
                        base=model.predict_one_step(batch);special=expert.predict_one_step(batch);f=flag[offset:offset+len(base)].to(base.device)
                        values.append(torch.where(f[:,None],special,base).cpu());offset+=len(base)
                soft=torch.cat(values);atomic_save(soft,soft_path);atomic_json(out/'soft_identity.json',soft_identity);atomic_json(out/'soft_sha256.json',dict(sha256=digest(soft_path)));del expert
            if soft.shape!=(len(native),199) or not torch.isfinite(soft).all() or (soft<0).any() or (soft>1).any():raise ValueError('Invalid teacher target shape/probabilities')
            restore_rng(preserved,train);train=DataLoader(SoftDataset(native,soft),batch_size=32,sampler=sampler,num_workers=0)
            original=model.train_one_step
            def step(self,data,**kwargs):
                clean={k:v for k,v in data.items() if k!='_soft_target'};prediction,loss=original(clean,**kwargs)
                mask=data['smasks'].to(prediction.device).bool();target=data['_soft_target'].to(prediction.device)
                return prediction,loss+kd*torch.nn.functional.binary_cross_entropy(prediction[mask].double(),target[mask].double())
            model.train_one_step=types.MethodType(step,model)
        atomic_json(out/'teacher_identity.json',dict(spec=spec,weak_training_uids=len(weak),weak_fragments=int(flag.sum()),
            original_bce_preserved=True,teacher_prediction_scope='in-sample causal training fragments; not OOF soft predictions',
            selection_scope='fold0 development, unchanged native AUC selection',source_sha256={str(p):digest(Path(p)) for p in model.resume_source_dependencies}))
        opt=torch.optim.Adam(model.parameters(),lr=.0001);os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        if a.preflight_only:
            for i,batch in enumerate(train):
                model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch);loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Specialist/distillation preflight has nonfinite gradients')
                opt.step()
                if i==1:break
            atomic_json(out/'preflight.json',dict(passed=True,scientific_training=False,steps=2,distill_weight=kd,expert_fraction=mix));return
        train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=0)
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False)
        stats=dict(completed_epochs=state['completed_epochs'],actual_epoch=state['best_epoch'],best_epoch=state['best_epoch'],selected_epoch=state['best_epoch'])
        atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
