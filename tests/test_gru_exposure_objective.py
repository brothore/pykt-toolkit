from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_exposure_objective import install_exposure,install_selective_pairs
from gru_data_v2_objective import install_objective


class Toy:
    version='gru'
    def __init__(self):
        self.model=SimpleNamespace(output_mode='an_irt',other_config={});self.w=torch.tensor([[.2,.8,.4,.7],[.6,.3,.8,.1]],requires_grad=True);self.calls=0
    def get_loss(self,p,y,mask):return torch.nn.functional.binary_cross_entropy(p[mask],y[mask])
    def predict_one_step(self,data,return_details=False):
        flags=torch.as_tensor(data.get('aux',False)).reshape(-1,1)
        p=torch.where(flags,self.w.flip(-1),self.w)
        outputs={key:p for key in ['y','y_question_all','y_concept_all','y_concept_next']}
        return (outputs,{}) if return_details else p
    def train_one_step(self,data):
        self.calls+=1;p=self.predict_one_step(data);return p,p.square().mean()


def batch():
    mask=torch.ones(2,4,dtype=torch.bool)
    return dict(smasks=mask,uid=torch.tensor([1,2]),shft_rseqs=torch.tensor([[0.,1.,0.,1.],[0.,1.,1.,0.]]),_teacher=torch.full((2,4),.5),_score=torch.zeros(2,4))


def test_default_exposure_matches_frozen_objective_losses_gradients_and_rng():
    a,b=Toy(),Toy();ga=torch.Generator().manual_seed(7);gb=torch.Generator().manual_seed(7);pool=[dict(aux=True),dict(aux=False)]
    install_objective(a,'related',.1,.02,pool,ga);install_exposure(b,pool,gb,10,.1,.02)
    for _ in range(20):
        la=a.train_one_step(batch())[1];lb=b.train_one_step(batch())[1]
        assert torch.equal(la,lb)
        assert torch.equal(torch.autograd.grad(la,a.w)[0],torch.autograd.grad(lb,b.w)[0])
    assert a.calls==b.calls==22 and torch.equal(ga.get_state(),gb.get_state())


@pytest.mark.parametrize('every,calls',[(1,40),(2,30),(10,22)])
def test_auxiliary_exposure_really_changes_without_removing_native_steps(every,calls):
    model=Toy();install_exposure(model,[dict(aux=True)],torch.Generator().manual_seed(3),every,.1,0)
    for _ in range(20):model.train_one_step(batch())
    assert model.calls==calls


def test_selective_pair_gradient_does_not_directly_touch_excluded_UID():
    model=Toy();data=batch();base=model.train_one_step(data)[1];native_grad=torch.autograd.grad(base,model.w)[0]
    install_selective_pairs(model,.3,torch.Generator().manual_seed(7),target_uids={1})
    loss=model.train_one_step(data)[1];difference=torch.autograd.grad(loss,model.w)[0]-native_grad
    assert difference[0].abs().sum()>0 and torch.equal(difference[1],torch.zeros_like(difference[1]))
    assert model._combined_stats['eligible_UIDs']==1
