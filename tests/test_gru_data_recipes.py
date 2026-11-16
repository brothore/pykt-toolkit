"""Sampling bounds, past-only features and epoch-boundary draw recovery."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
from gru_data_recipes import bounded_weights,fragment_features,RecipeSampler


def test_bounded_weights_and_uniform():
    for strength in [0,.25,.5,1]:
        w=bounded_weights(np.linspace(0,1,100),strength)
        assert float(w.max())<=2+1e-12 and float(w.min())>0
        assert float(w.mean())==pytest.approx(1)
    assert torch.equal(bounded_weights([0,1],0),torch.ones(2,dtype=torch.double))


def data():
    r=np.asarray([0]*22+[1]*18);q=np.arange(40)%5
    raw=pd.DataFrame([dict(uid=7,fold=1,responses=','.join(map(str,r)),questions=','.join(map(str,q)))])
    ds=SimpleNamespace(dori=dict(uid=torch.tensor([7,7]),rseqs=torch.tensor(r.reshape(2,20)),qseqs=torch.tensor(q.reshape(2,20))))
    return ds,raw


def test_sampler_state_features_ignore_future_responses():
    ds,raw=data();a=fragment_features(ds,raw,[1]);assert a.iloc[1].low_state==1
    r=np.fromstring(raw.iloc[0].responses,sep=',',dtype=int);r[21:]=1-r[21:]
    raw.loc[0,'responses']=','.join(map(str,r));ds.dori['rseqs']=torch.tensor(r.reshape(2,20))
    b=fragment_features(ds,raw,[1]);pd.testing.assert_frame_equal(a,b)
    with pytest.raises(ValueError):fragment_features(ds,raw,[2])


def test_sampler_epoch_resume_draws_match(tmp_path):
    features=pd.DataFrame(dict(uid=[1,1,2,2],length=[20]*4,low_state=[0,1,0,1],turn=[0,1,1,0],interleaving=[0,.5,1,0],rare=[0]*4))
    first=RecipeSampler(features,'curriculum',.5,tmp_path,42)
    list(first);saved=first.generator.get_state();first.set_epoch(2);expected=list(first)
    restored=RecipeSampler(features,'curriculum',.5,tmp_path,999);restored.generator.set_state(saved);restored.set_epoch(2)
    assert list(restored)==expected
