from pathlib import Path
from types import SimpleNamespace
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_combined_objective import GeneratorBundle, install_combined_pairs, epoch_statistics
from gru_uid_pair_objective import uid_pair_loss, native_fusion_logit


def test_bundle_replays_both_independent_samplers():
    a=torch.Generator().manual_seed(4242);b=torch.Generator().manual_seed(6242)
    bundle=GeneratorBundle(a,b);state=bundle.get_state()
    first=[torch.rand(5,generator=g) for g in (a,b)]
    bundle.set_state(state)
    assert all(torch.equal(x,torch.rand(5,generator=g)) for x,g in zip(first,(a,b)))


class Toy:
    version='gru'
    def __init__(self):
        self.model=SimpleNamespace(output_mode='an_irt',other_config={})
        self.w=torch.tensor([[.2,.8,.4,.7]],requires_grad=True)
    def predict_one_step(self,data,return_details=False):
        p=self.w if not data.get('aux',False) else self.w.flip(-1)
        outputs={k:p for k in ['y','y_question_all','y_concept_all','y_concept_next']}
        return (outputs,{}) if return_details else p
    def train_one_step(self,data):
        p=self.predict_one_step(data)
        auxiliary=self.predict_one_step({'aux':True})
        return p, p.sum()+auxiliary.sum()


def test_auxiliary_forward_does_not_replace_native_ranking_targets():
    m=Toy();batch=dict(shft_rseqs=torch.tensor([[0.,1.,0.,1.]]),smasks=torch.ones(1,4,dtype=torch.bool),uid=torch.tensor([1]))
    out,_=m.predict_one_step(batch,True)
    expected,_=uid_pair_loss(native_fusion_logit(m,out),batch['shft_rseqs'],batch['smasks'],batch['uid'],'uid',torch.Generator().manual_seed(7))
    install_combined_pairs(m,'uid',.1,torch.Generator().manual_seed(7))
    _,loss=m.train_one_step(batch)
    assert torch.allclose(loss,2*m.w.sum()+.1*expected)
    assert m._combined_details is None and not m._combined_stats['sums'].requires_grad
    assert epoch_statistics(m)['steps']==1
    loss.backward();assert torch.isfinite(m.w.grad).all()


def test_zero_strength_keeps_original_gradients_and_pair_rng():
    m=Toy();before=m.train_one_step({})[1];gradient=torch.autograd.grad(before,m.w)[0]
    g=torch.Generator().manual_seed(7);state=g.get_state()
    install_combined_pairs(m,'uid',0,g);after=m.train_one_step({})[1]
    assert torch.equal(before,after) and torch.equal(gradient,torch.autograd.grad(after,m.w)[0])
    assert torch.equal(state,g.get_state())
