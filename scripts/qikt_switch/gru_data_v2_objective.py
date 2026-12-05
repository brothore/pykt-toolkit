"""Dense target weighting and additive view supervision, native heads retained."""
from collections import defaultdict
import types
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def training_scores(dataset,raw):
    raw=raw[raw.fold.isin([1,2,3,4])]
    if not raw.uid.is_unique:raise ValueError('Training UIDs must be unique')
    lookup={int(row.uid):np.fromstring(row.responses,sep=',',dtype=int) for row in raw.itertuples()}
    prefix=torch.zeros((len(dataset),199));classes=torch.ones_like(prefix);offset=defaultdict(int)
    for index,(uid,responses) in enumerate(zip(dataset.dori['uid'],dataset.dori['rseqs'])):
        uid=int(uid);labels=lookup[uid];n=int((responses>=0).sum());start=offset[uid]
        if not np.array_equal(responses[:n].numpy().astype(int),labels[start:start+n]):raise ValueError('Raw/native fragment alignment mismatch')
        p=float(labels.mean())
        for local in range(1,n):
            target=start+local;past=labels[max(0,target-20):target]
            if len(past)>=10 and past.mean()<.4:prefix[index,local-1]=1-float(past.mean())
            if 0<p<1:classes[index,local-1]=min(2.,.5/(p if labels[target] else 1-p))
        offset[uid]+=n
    return dict(prefix=prefix,classes=classes)


class DenseTargets(Dataset):
    def __init__(self,native,teacher,scores):
        if teacher.shape!=scores.shape or teacher.shape!=(len(native),199):raise ValueError('Training-cache shapes differ')
        self.native=native;self.teacher=teacher;self.scores=scores
    def __len__(self):return len(self.native)
    def __getitem__(self,index):return {**self.native[index],'_teacher':self.teacher[index],'_score':self.scores[index]}


def normalized_weights(score,mask,mode,strength):
    if not 0<=strength<=.5 or mode not in ['anchor','prefix','classes','related','full']:raise ValueError('Invalid dense weighting configuration')
    if mode=='prefix':weight=1+strength*score
    elif mode=='classes':weight=1+strength*(score-1)
    else:weight=torch.ones_like(score)
    if not mask.any() or not torch.isfinite(weight).all() or (weight<=0).any():raise ValueError('Invalid weighted targets')
    return weight/weight[mask].mean()


def install_objective(model,mode,strength,anchor,extra=None,aux_generator=None):
    """Aux RNG is attached to loader.sampler.generator by the caller."""
    original_step=model.train_one_step;original_loss=model.get_loss;model._v2_weight=None;model._v2_step=0;model._v2_epoch=1
    def get_loss(self,prediction,truth,mask):
        if self._v2_weight is None:return original_loss(prediction,truth,mask)
        selected=mask.bool();weights=self._v2_weight.to(prediction.device)[selected].double()
        return (F.binary_cross_entropy(prediction[selected].double(),truth[selected].double(),reduction='none')*weights).mean()
    model.get_loss=types.MethodType(get_loss,model)
    def step(self,batch,**kwargs):
        clean={key:value for key,value in batch.items() if not key.startswith('_')};mask=clean['smasks'].bool();self._v2_step+=1
        score=batch['_score'];weighted=mode in ['prefix','classes'] and strength!=0
        self._v2_weight=normalized_weights(score,mask,mode,strength) if weighted else None
        try:prediction,loss=original_step(clean,**kwargs)
        finally:self._v2_weight=None
        selected=mask.to(prediction.device)
        if anchor:
            p=prediction[selected].double().clamp(1e-7,1-1e-7);q=batch['_teacher'].to(p.device)[selected].double().clamp(1e-7,1-1e-7)
            kl=F.binary_cross_entropy(p,q)-F.binary_cross_entropy(q,q)
            loss=loss+anchor*kl
        if extra is not None and self._v2_step%10==0:
            from torch.utils.data._utils.collate import default_collate
            indices=torch.randint(len(extra),(len(mask),),generator=aux_generator).tolist();view=default_collate([extra[index] for index in indices])
            _,auxiliary=original_step(view);loss=loss+strength*auxiliary
        return prediction,loss
    model.train_one_step=types.MethodType(step,model)
    return model
