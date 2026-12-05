"""One shared GPU teacher cache and CPU target statistics for the V2 batch."""
import argparse
from pathlib import Path
import json
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pykt.datasets.que_data_loader import KTQueDataset
from evaluate_validation import load_run,load_saved_model
from prediction_progress import atomic_json,digest
from resumable_qikt import atomic_save
from gru_data_v2_objective import training_scores


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();plan=json.loads((root/'plan.json').read_text());folder=root/'shared';folder.mkdir(exist_ok=True)
    c,paths=load_run(plan['baseline_checkpoint']);cfg=c['data_config'];identity={str(p):digest(p) for p in [paths['checkpoint_path'],paths['fragment_path'],paths['raw_path'],Path(__file__),Path(__file__).with_name('gru_data_v2_objective.py')]}
    ready=folder/'ready.json'
    if ready.exists():
        old=json.loads(ready.read_text())
        if old['input_identity']!=identity:raise ValueError('Shared preparation source changed')
        for name,sha in old['artifacts'].items():
            if digest(folder/name)!=sha:raise ValueError('Shared cache changed')
        return
    torch.set_num_threads(2);ds=KTQueDataset(str(paths['fragment_path']),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
    scores=training_scores(ds,pd.read_csv(paths['raw_path']));atomic_save(scores,folder/'scores.pt')
    model=load_saved_model(c,paths,device='cuda');model.model.eval();values=[]
    with torch.no_grad():
        for batch in DataLoader(ds,batch_size=32,num_workers=0):values.append(model.predict_one_step(batch).cpu())
    teacher=torch.cat(values)
    if teacher.shape!=(len(ds),199) or not torch.isfinite(teacher).all() or (teacher<0).any() or (teacher>1).any():raise ValueError('Invalid teacher predictions')
    atomic_save(teacher,folder/'teacher.pt');atomic_json(ready,dict(passed=True,training_fragments=len(ds),fold0_used=False,teacher_scope='B0 in-sample causal predictions for protection, not independent OOF',input_identity=identity,artifacts={name:digest(folder/name) for name in ['scores.pt','teacher.pt']}))


if __name__=='__main__':main()
