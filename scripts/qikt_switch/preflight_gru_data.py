"""CPU preflight on the actual KTQueDataset container and saved GRU weights."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pykt.datasets.que_data_loader import KTQueDataset
from evaluate_validation import load_run
from gru_data_recipes import fragment_features,RecipeSampler
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    design=json.loads((a.root/'design.json').read_text());c,paths=load_run(design['baseline_checkpoint']);cfg=c['data_config']
    dataset=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
    features=fragment_features(dataset,pd.read_csv(paths['raw_path']),[1,2,3,4]);features.to_csv(a.root/'preflight_fragment_features.csv',index=False)
    sampler=RecipeSampler(features,'low_state',.5,a.root,42);batch=next(iter(DataLoader(dataset,batch_size=2,sampler=sampler)))
    factory=importlib.import_module('pykt.models.init_model');factory.device='cpu';settings=copy.deepcopy(c['model_config']);settings.pop('learning_rate',None)
    model=factory.init_model('qikt_mamba',settings,cfg,'attn');model.load_state_dict(torch.load(paths['checkpoint_path'],map_location='cpu',weights_only=True))
    grus=[x for x in model.modules() if isinstance(x,torch.nn.GRU)]
    if len(grus)!=2:raise ValueError('Unexpected backbone')
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    for _ in range(2):
        model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch)
        if not torch.isfinite(loss):raise ValueError('Nonfinite real-container loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradients')
        opt.step()
    atomic_json(a.root/'cpu_preflight.json',dict(passed=True,real_container=type(dataset).__name__,native_training_fragments=len(dataset),GRU_branches=2,finite_steps=2,
        supported_sampler_recipes=['uniform','low_state','turn','curriculum','rare','uid_balance'],low_state_nonzero=int((features.low_state>0).sum()),turn_nonzero=int((features.turn>0).sum()),validation_used_for_sampling=False))


if __name__=='__main__':main()
