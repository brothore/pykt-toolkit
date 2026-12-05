from pathlib import Path
import sys
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_temporal_objective import pair_coefficient,uid_mean_logit_loss
from gru_combined_objective import install_combined_pairs
from test_gru_combined_objective import Toy


def test_curricula_are_pure_epoch_functions_for_checkpoint_recovery():
    assert [pair_coefficient('early',e,.1) for e in [1,10,11,25]] == [.1,.1,0,0]
    assert [pair_coefficient('middle',e,.1) for e in [10,11,20,21]] == [0,.1,.1,0]
    assert pair_coefficient('decay',5,.1)==.1
    assert pair_coefficient('decay',20,.1)==0
    assert pair_coefficient('decay',40,.1)==0
    assert 0<pair_coefficient('decay',12,.1)<.1
    with pytest.raises(ValueError):pair_coefficient('typo',1,.1)


def test_mutable_cpu_coefficient_reuses_native_pair_hook_without_new_rng_on_zero():
    m=Toy();g=torch.Generator().manual_seed(7);coefficient=torch.tensor(.1,dtype=torch.float64)
    batch=dict(shft_rseqs=torch.tensor([[0.,1.,0.,1.]]),smasks=torch.ones(1,4,dtype=torch.bool),uid=torch.tensor([1]))
    install_combined_pairs(m,'fragment',coefficient,g)
    _,first=m.train_one_step(batch);assert first>2*m.w.sum()
    coefficient.zero_();rng=g.get_state().clone()
    _,second=m.train_one_step(batch)
    assert torch.equal(second,2*m.w.sum()) and torch.equal(rng,g.get_state())


def test_mean_anchor_allows_balanced_within_UID_changes_but_penalizes_UID_shift():
    teacher=torch.full((2,4),.5,dtype=torch.double);mask=torch.ones_like(teacher,dtype=torch.bool);uids=torch.tensor([7,8])
    balanced=torch.tensor([[-1.,1.,-2.,2.],[2.,-2.,1.,-1.]],dtype=torch.double).sigmoid().requires_grad_()
    assert uid_mean_logit_loss(balanced,teacher,mask,uids)<1e-20
    shifted=torch.tensor([[1.,1.,1.,1.],[-2.,-2.,-2.,-2.]],dtype=torch.double).sigmoid().requires_grad_()
    loss=uid_mean_logit_loss(shifted,teacher,mask,uids)
    assert torch.allclose(loss,torch.tensor(2.5,dtype=torch.double))
    loss.backward();assert torch.isfinite(shifted.grad).all()
