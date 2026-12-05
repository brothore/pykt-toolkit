from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_uid_pair_objective import uid_pair_loss,install_uid_pairs


def fixture():
    logits=torch.tensor([[.1,.8,.3,-.2],[.4,.1,.7,.2],[-.2,.3,.2,.5]],requires_grad=True)
    labels=torch.tensor([[0.,1.,0.,1.],[1.,0.,1.,0.],[0.,1.,0.,1.]])
    return logits,labels,torch.ones_like(labels,dtype=torch.bool),torch.tensor([5,5,8])


def test_UID_offsets_cancel_and_pairs_never_compare_different_UIDs():
    logits,labels,mask,uids=fixture();shift=torch.tensor([[20.],[20.],[-10.]])
    for mode in ['uid','fragment','hard']:
        a,_=uid_pair_loss(logits,labels,mask,uids,mode,torch.Generator().manual_seed(42))
        b,_=uid_pair_loss(logits+shift,labels,mask,uids,mode,torch.Generator().manual_seed(42))
        assert torch.allclose(a,b,atol=1e-6)


def test_rng_recovery_and_fragment_restriction():
    logits,labels,mask,uids=fixture();generator=torch.Generator().manual_seed(7);state=generator.get_state();a,sa=uid_pair_loss(logits,labels,mask,uids,'fragment',generator)
    recovered=torch.Generator();recovered.set_state(state);b,sb=uid_pair_loss(logits,labels,mask,uids,'fragment',recovered)
    assert torch.equal(a,b) and int(sa['cross_pairs'])==int(sb['cross_pairs'])==0
    _,allstats=uid_pair_loss(logits,labels,mask,uids,'uid',torch.Generator().manual_seed(3))
    assert int(allstats['cross_pairs'])>0


def test_better_correct_incorrect_order_reduces_pair_loss():
    logits,labels,mask,uids=fixture()
    for mode in ['uid','fragment','hard']:
        before,_=uid_pair_loss(logits,labels,mask,uids,mode,torch.Generator().manual_seed(42))
        after,_=uid_pair_loss(logits+4*labels-2,labels,mask,uids,mode,torch.Generator().manual_seed(42))
        assert after<before
    all_one=torch.ones_like(labels);loss,stats=uid_pair_loss(logits,all_one,mask,uids,'uid',torch.Generator().manual_seed(42));assert loss==0 and stats['pairs']==0


def test_zero_strength_preserves_original_loss_and_gradient():
    class Toy:
        def __init__(self):self.w=torch.tensor([.2,.8],requires_grad=True)
        def predict_one_step(self,data,return_details=False):return self.w
        def train_one_step(self,data):
            p=self.predict_one_step(data);return p,torch.nn.functional.binary_cross_entropy(p,data['y'])
    model=Toy();batch={'y':torch.tensor([0.,1.])};before=model.train_one_step(batch)[1];ga=torch.autograd.grad(before,model.w)[0]
    install_uid_pairs(model,'uid',0,torch.Generator().manual_seed(42));after=model.train_one_step(batch)[1];gb=torch.autograd.grad(after,model.w)[0]
    assert torch.equal(before,after) and torch.equal(ga,gb)
