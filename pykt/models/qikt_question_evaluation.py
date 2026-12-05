"""Question-window late fusion for joint-KC QIKT, without KC expansion."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.metrics import roc_auc_score,accuracy_score


def singleton_mean(scores):
    """Same four-decimal Python rounding as evaluate_model.late_fusion."""
    return np.asarray([round(float(value),4) for value in scores],dtype=np.float64)


class JointQuestionWindows(Dataset):
    """Attach absolute target positions to native que sliding windows only.

    The first native window scores all shifted targets, subsequent windows
    score the final target. Non-overlapping training fragments are rejected.
    """
    def __init__(self,dataset):
        self.dataset=dataset;self.offsets=[];next_index=defaultdict(lambda:1);seen=set()
        for uid,mask in zip(dataset.dori['uid'],dataset.dori['smasks']):
            uid=int(uid);selected=(mask[1:]!=-1);n=int(selected.sum())
            if n<1 or (uid in seen and (n!=1 or not bool(selected[-1]))):raise ValueError('Requires original question sliding windows')
            self.offsets.append(next_index[uid]);next_index[uid]+=n;seen.add(uid)
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        data=self.dataset[index];mask=data['smasks'].bool();qidx=torch.full(mask.shape,-1,dtype=torch.long);count=int(mask.sum());qidx[mask]=torch.arange(self.offsets[index],self.offsets[index]+count)
        return data,dict(orirow=torch.as_tensor(data['uid']),qidxs=qidx)


def evaluate_joint_questions(model,loader,save_path=''):
    model.model.eval();records=[];seen=set()
    with torch.no_grad():
        for data,meta in loader:
            prediction=model.predict_one_step(data).detach().cpu();mask=data['smasks'].bool().cpu();truth=data['shft_rseqs'].cpu();qidx=meta['qidxs'] if 'qidxs' in meta else meta['qidx'];uids=meta['orirow']
            for b,t in zip(*torch.where(mask)):
                uid=int(uids[b]);index=int(qidx[b,t]);key=(uid,index)
                if index<1 or key in seen:raise ValueError('Duplicate or invalid question target')
                seen.add(key);question=int(data['shft_qseqs'][b,t]);concepts=[int(v) for v in data['shft_cseqs'][b,t] if int(v)>=0]
                records.append([uid,index,int(truth[b,t]),float(prediction[b,t]),','.join([str(question)]*len(concepts)),','.join(map(str,concepts))])
    if not records:raise ValueError('No selected question targets')
    labels=np.asarray([row[2] for row in records]);scores=np.asarray([row[3] for row in records]);mean=singleton_mean(scores)
    if not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any() or not np.isin(labels,[0,1]).all():raise ValueError('Invalid probabilities or labels')
    if len(np.unique(labels))!=2:raise ValueError('AUC requires both label classes')
    aucs={'late_mean':float(roc_auc_score(labels,mean)),'late_vote':float(roc_auc_score(labels,scores)),'late_all':float(roc_auc_score(labels,scores))}
    accs={'late_mean':float(accuracy_score(labels,mean>=.5)),'late_vote':float(accuracy_score(labels,scores>=.5)),'late_all':float(accuracy_score(labels,scores>=.5))}
    if save_path:
        path=Path(save_path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w') as stream:
            writer=csv.writer(stream,delimiter='\t');writer.writerow(['orirow','qidx','late_trues','late_mean','questions','concepts','raw_prediction'])
            for row,value in zip(records,mean):writer.writerow([*row[:3],value,*row[4:],row[3]])
    return aucs,accs
