"""Same-UID ranking supervision; inputs and original pointwise heads unchanged."""
from collections import defaultdict
import types
import torch
from torch.nn import functional as F


def native_fusion_logit(model,outputs):
    if model.version!='gru' or model.model.output_mode!='an_irt':raise ValueError('Scoped to original dual-GRU an_irt baseline')
    values=[]
    for key,weight in [('y_question_all','output_q_all_lambda'),('y_concept_all','output_c_all_lambda'),('y_concept_next','output_c_next_lambda')]:
        p=outputs[key];values.append(torch.log(p/(1-p+1e-8)+1e-8)*model.model.other_config.get(weight,1.))
    return sum(values)


def uid_pair_loss(logits,labels,mask,uids,mode,generator,keep=64):
    if mode not in ['uid','fragment','hard'] or keep<1:raise ValueError('Invalid pair sampling')
    device=logits.device;labels=labels.detach().cpu();mask=mask.detach().cpu().bool();uids=torch.as_tensor(uids).cpu().tolist();length=logits.shape[1];flat=logits.reshape(-1);grouped=defaultdict(list)
    for row,uid in enumerate(uids):grouped[int(uid)].append(row)
    losses=[];count=0;cross=torch.zeros((),device=device);active=0
    for uid,rows in grouped.items():
        positive=[];negative=[];per_fragment=[]
        for row in rows:
            pos=torch.where(mask[row]&(labels[row]==1))[0]+row*length;neg=torch.where(mask[row]&(labels[row]==0))[0]+row*length
            positive.append(pos);negative.append(neg)
            if len(pos) and len(neg):per_fragment.append((pos,neg))
        pos=torch.cat(positive);neg=torch.cat(negative)
        if not len(pos) or not len(neg):continue
        if mode=='fragment':
            if not per_fragment:continue
            weights=torch.tensor([len(p)*len(n) for p,n in per_fragment],dtype=torch.double);n=min(keep,int(weights.sum()));which=torch.multinomial(weights,n,replacement=True,generator=generator);ps=[];ns=[]
            for i,(p,nv) in enumerate(per_fragment):
                size=int((which==i).sum())
                if size:ps.append(p[torch.randint(len(p),(size,),generator=generator)]);ns.append(nv[torch.randint(len(nv),(size,),generator=generator)])
            positive_indices=torch.cat(ps);negative_indices=torch.cat(ns)
        else:
            n=min(256 if mode=='hard' else keep,len(pos)*len(neg));positive_indices=pos[torch.randint(len(pos),(n,),generator=generator)];negative_indices=neg[torch.randint(len(neg),(n,),generator=generator)]
        margins=flat[positive_indices.to(device)]-flat[negative_indices.to(device)];is_cross=(positive_indices//length!=negative_indices//length).to(device)
        if mode=='hard':
            chosen=torch.topk(margins.detach(),min(keep,len(margins)),largest=False).indices;margins=margins[chosen];is_cross=is_cross[chosen]
        losses.append(F.softplus(-margins.double()).mean());count+=len(margins);cross=cross+is_cross.sum();active+=1
    loss=torch.stack(losses).mean() if losses else flat.sum()*0
    return loss,dict(eligible_UIDs=active,UIDs_in_batch=len(grouped),pairs=count,cross_pairs=cross.detach(),loss=loss.detach())


def install_uid_pairs(model,mode,strength,generator,keep=64):
    """Install after the frozen V2 anchor; capture the same native forward."""
    original_predict=model.predict_one_step;original_step=model.train_one_step;model._pair_capture=False;model._pair_details=None
    model._pair_stats=dict(steps=0,base_loss=0.,pair_loss=0.,weighted_pair_loss=0.,pairs=0,cross_pairs=0,eligible_UIDs=0)
    def predict(self,data,return_details=False,**kwargs):
        if not self._pair_capture:return original_predict(data,return_details=return_details,**kwargs)
        outputs,processed=original_predict(data,return_details=True,**kwargs);self._pair_details=(outputs,processed)
        return (outputs,processed) if return_details else outputs['y']
    model.predict_one_step=types.MethodType(predict,model)
    def step(self,batch,**kwargs):
        if strength==0:return original_step(batch,**kwargs)
        self._pair_capture=True
        try:prediction,base=original_step(batch,**kwargs)
        finally:self._pair_capture=False
        outputs,processed=self._pair_details;self._pair_details=None;logits=native_fusion_logit(self,outputs)
        pair,statistics=uid_pair_loss(logits,batch['shft_rseqs'],batch['smasks'],batch['uid'],mode,generator,keep)
        stats=self._pair_stats;stats['steps']+=1;stats['base_loss']+=float(base.detach().cpu());stats['pair_loss']+=float(pair.detach().cpu());stats['weighted_pair_loss']+=float((strength*pair).detach().cpu());stats['pairs']+=statistics['pairs'];stats['cross_pairs']+=int(statistics['cross_pairs'].cpu());stats['eligible_UIDs']+=statistics['eligible_UIDs']
        return prediction,base+strength*pair
    model.train_one_step=types.MethodType(step,model);return model
