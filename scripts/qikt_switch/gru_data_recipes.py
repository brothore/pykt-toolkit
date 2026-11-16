"""Training-only fragment sampling; no held-out UID or future response features."""
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Sampler
from prediction_progress import atomic_json


def bounded_weights(scores,strength):
    scores=torch.as_tensor(scores,dtype=torch.double)
    if not torch.isfinite(scores).all() or (scores<0).any() or (scores>1).any() or not 0<=strength<=1:
        raise ValueError('Scores/strength must be in [0,1]')
    w=(1+strength*(scores-scores.mean())).clamp_min(.25)
    return w/w.mean()


def fragment_features(dataset,raw,training_folds):
    """Only history through fragment's first context question informs state."""
    frame=raw[raw.fold.isin(training_folds)].copy()
    if not frame.uid.is_unique:raise ValueError('Unique raw UIDs required')
    lookup={int(r.uid):r for r in frame.itertuples()};frequencies=Counter()
    for row in lookup.values():frequencies.update(map(int,str(row.questions).split(',')))
    if not frequencies:raise ValueError('No training-fold questions for sampling statistics')
    rare=np.quantile(list(frequencies.values()),.25);offsets=defaultdict(int);features=[]
    d=dataset.dori
    for uid,rs,qs in zip(d['uid'],d['rseqs'],d['qseqs']):
        uid=int(uid)
        if uid not in lookup:raise ValueError('A nontraining UID entered sampling')
        row=lookup[uid];all_r=np.fromstring(row.responses,sep=',',dtype=int);all_q=np.fromstring(row.questions,sep=',',dtype=int)
        start=offsets[uid];n=int((rs>=0).sum());r=rs[:n].numpy().astype(int);q=qs[:n].numpy().astype(int)
        if not np.array_equal(r,all_r[start:start+n]) or not np.array_equal(q,all_q[start:start+n]):raise ValueError('Fragment/raw alignment differs')
        prefix=all_r[max(0,start-19):start+1]
        low=float(1-prefix.mean()) if len(prefix)>=10 and prefix.mean()<.4 else 0.
        turn=float(len(prefix)>=3 and prefix[-1]!=prefix[-2] and prefix[-2]==prefix[-3])
        flip=float(np.mean(prefix[1:]!=prefix[:-1])) if len(prefix)>1 else 0.
        rarity=float(np.mean([frequencies[int(k)]<=rare for k in q[1:]])) if len(q)>1 else 0.
        features.append(dict(uid=uid,start=start,length=n,low_state=low,turn=turn,interleaving=flip,rare=rarity))
        offsets[uid]+=n
    if not features:raise ValueError('No training fragments')
    return pd.DataFrame(features)


class RecipeSampler(Sampler):
    """Fixed optimizer-step budget, epoch-aware weights, RNG saved by trainer."""
    def __init__(self,features,recipe,strength,output,seed=42):
        self.features=features;self.recipe=recipe;self.strength=strength;self.output=output
        self.generator=torch.Generator().manual_seed(seed);self.epoch=1
        if recipe not in ['uniform','low_state','turn','curriculum','rare','uid_balance']:raise ValueError('Unknown sampling recipe')
    def __len__(self):return len(self.features)
    def set_epoch(self,epoch):self.epoch=epoch
    def __iter__(self):
        f=self.features
        if self.recipe=='uniform':score=np.zeros(len(f))
        elif self.recipe=='curriculum':
            difficulty=np.maximum(f.low_state.to_numpy(),f.interleaving.to_numpy())
            phase=min(1.,max(0.,(self.epoch-1)/14))
            score=(1-phase)*(1-difficulty)+phase*difficulty
        elif self.recipe=='uid_balance':
            count=f.uid.value_counts();score=np.asarray([1/count[u] for u in f.uid]);score/=score.max()
        else:score=f[self.recipe].to_numpy()
        weights=bounded_weights(score,self.strength)
        indices=torch.multinomial(weights,len(self),replacement=True,generator=self.generator).tolist()
        audit=dict(epoch=self.epoch,recipe=self.recipe,strength=self.strength,
            sampling_weight_min=float(weights.min()),sampling_weight_max=float(weights.max()),
            draws=len(indices),unique_fragments=len(set(indices)),
            selected_fragment_valid_positions=int(sum(int(f.iloc[i].length)-1 for i in indices)),
            draw_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest())
        atomic_json(self.output/f'sampling_epoch_{self.epoch:03d}.json',audit)
        yield from indices
