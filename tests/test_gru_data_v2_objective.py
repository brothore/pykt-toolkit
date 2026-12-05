from pathlib import Path
import sys
from types import SimpleNamespace
import pandas as pd
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_data_v2_objective import training_scores,normalized_weights,install_objective


class Fragments:
    def __init__(self,labels):self.dori={'uid':[7],'rseqs':torch.tensor([labels])}
    def __len__(self):return 1


def test_prefix_weights_ignore_current_and_future_answers():
    labels=[0]*12+[i%2 for i in range(188)];raw=pd.DataFrame([dict(uid=7,fold=1,responses=','.join(map(str,labels)))])
    first=training_scores(Fragments(labels),raw)
    changed=labels.copy();changed[10]=1;raw2=raw.copy();raw2['responses']=[','.join(map(str,changed))]
    second=training_scores(Fragments(changed),raw2)
    assert torch.equal(first['prefix'][:,:10],second['prefix'][:,:10])
    assert first['prefix'][0,9]==1
    assert not torch.equal(first['prefix'][:,10:],second['prefix'][:,10:])


def test_weights_preserve_mean_and_padding_does_not_rescale():
    score=torch.tensor([[0.,.7,100.]])
    mask=torch.tensor([[True,True,False]])
    w=normalized_weights(score,mask,'prefix',.25)
    assert torch.isclose(w[mask].mean(),torch.tensor(1.))
    assert w[0,1]>w[0,0]


def test_zero_intervention_calls_original_head_loss_exactly():
    class Toy:
        def __init__(self):self.value=torch.tensor([.2,.8],requires_grad=True)
        def get_loss(self,p,y,mask):return F.binary_cross_entropy(p[mask].double(),y[mask].double())
        def train_one_step(self,data):return self.value,self.get_loss(self.value,data['y'],data['smasks'])
    model=Toy();data={'y':torch.tensor([0.,1.]),'smasks':torch.tensor([True,True]),'_score':torch.zeros(2),'_teacher':torch.zeros(2)}
    before=model.train_one_step(data)[1];expected=torch.autograd.grad(before,model.value)[0]
    install_objective(model,'anchor',0,0)
    after=model.train_one_step(data)[1];actual=torch.autograd.grad(after,model.value)[0]
    assert torch.equal(before,after) and torch.equal(expected,actual)
