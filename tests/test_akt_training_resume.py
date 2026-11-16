"""The same Adam updates survive an epoch-boundary stop for every AKT arm."""
import copy
import json
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
import train_akt_mechanism as trainer


@pytest.mark.parametrize('mechanism', ['baseline','ukt_cov','mtkt_cic','mtkt_time','lef_additive'])
def test_epoch_resume_matches_uninterrupted_adam_and_rng(tmp_path, monkeypatch, mechanism):
    config=json.loads(Path('logs/akt_mechanism_v1_20261115/baseline_config.json').read_text())
    config=copy.deepcopy(config)
    config['params'].update(num_epochs=2,batch_size=2)
    config['data_config'].update(num_q=10,num_c=7)
    config['model_config'].update(d_model=8,n_blocks=1,num_attn_heads=2,d_ff=8)
    config.update(mechanism=mechanism,scale=.1)
    q=torch.tensor([[0,1,2,3,4,5],[5,4,3,2,1,0]])
    r=torch.tensor([[0,1,0,1,0,1],[1,0,1,0,1,0]])
    d={}
    for key,tensor in [('qseqs',q),('cseqs',q),('rseqs',r)]:
        d[key]=tensor[:,:-1];d['shft_'+key]=tensor[:,1:]
    d['smasks']=torch.ones_like(q[:,:-1],dtype=torch.bool)
    gaps={}
    for key in ['rgaps','sgaps','pcounts']:
        gaps[key]=q[:,:-1];gaps['shft_'+key]=q[:,1:]
    batches=[(d,gaps)]
    monkeypatch.setattr(trainer,'loaders',lambda _: (batches,batches))
    full=tmp_path/'full';resumed=tmp_path/'resumed'
    assert trainer.train(config,full,device='cpu')==0
    assert trainer.train(config,resumed,epoch_hook=lambda epoch:epoch==1,device='cpu')==130
    assert trainer.train(config,resumed,device='cpu')==0
    a=torch.load(full/'resume.pt',weights_only=False,map_location='cpu')
    b=torch.load(resumed/'resume.pt',weights_only=False,map_location='cpu')
    assert a['steps']==b['steps']==2
    assert a['selected_epoch']==b['selected_epoch']
    for key in a['model']:assert torch.equal(a['model'][key],b['model'][key]),key
    for key in a['optimizer']['state']:
        for field,value in a['optimizer']['state'][key].items():
            assert torch.equal(value,b['optimizer']['state'][key][field]),(key,field)
    assert torch.equal(a['rng']['torch'],b['rng']['torch'])
