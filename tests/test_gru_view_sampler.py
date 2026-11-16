"""Homogeneous source batches and exact epoch-boundary generator recovery."""
from pathlib import Path
import sys
import torch
from torch.utils.data import TensorDataset,DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from train_gru_views import ViewBatchSampler,ScheduledViews
from gru_data_controls import control_assessment
import pandas as pd


def test_homogeneous_batches_and_loader_rng_recovery(tmp_path):
    generator=torch.Generator().manual_seed(42);sampler=ViewBatchSampler(101,23,.5,generator,tmp_path,batch=8)
    ds=TensorDataset(torch.arange(124));loader=DataLoader(ds,batch_sampler=sampler,generator=generator,num_workers=0)
    first=[b[0] for b in loader]
    assert sum(len(b) for b in first)==101
    assert all(bool((b<101).all()) or bool((b>=101).all()) for b in first)
    state=generator.get_state();sampler.set_epoch(2);expected=[b[0] for b in loader]
    gen2=torch.Generator();gen2.set_state(state);s2=ViewBatchSampler(101,23,.5,gen2,tmp_path,batch=8);s2.set_epoch(2)
    actual=[b[0] for b in DataLoader(ds,batch_sampler=s2,generator=gen2,num_workers=0)]
    assert all(torch.equal(a,b) for a,b in zip(expected,actual))


def test_original_gain_is_not_enough_when_control_better():
    p=pd.DataFrame(dict(orirow=range(10),n=[100]*10,minority=[20]*10,baseline_auc=[.4+i*.04 for i in range(10)],auc=[.41+i*.04 for i in range(10)])).set_index('orirow')
    control=pd.DataFrame(dict(orirow=range(10),auc=p.auc.to_numpy()+.01))
    result=control_assessment(p,control,.8,.81)
    assert not result['passed'] and result['deltas']['fixed_B0_weak20']<0


def test_schedule_routing_needs_no_hidden_rng():
    views=[[10,11,12],[20,21,22],[30,31,32]]
    progressive=ScheduledViews(views,'progressive',horizon=3)
    for epoch,expected in [(1,10),(3,10),(4,20),(6,20),(7,30),(100,30)]:
        progressive.set_epoch(epoch);assert progressive[0]==expected
    static=ScheduledViews(views,'static',3)
    static.set_epoch(2);before=[static[i] for i in range(3)]
    recovered=ScheduledViews(views,'static',3);recovered.set_epoch(2)
    assert before==[recovered[i] for i in range(3)]
