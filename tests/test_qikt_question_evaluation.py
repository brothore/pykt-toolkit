import numpy as np
import pandas as pd
import torch
from pykt.models.qikt_question_evaluation import singleton_mean,JointQuestionWindows,evaluate_joint_questions
from pykt.models.evaluate_model import late_fusion,evaluate_question
from torch.utils.data import DataLoader


def test_singleton_rule_matches_native_late_fusion():
    values=[0.,.12345,.49995,.50005,.99995,1.]
    for value,actual in zip(values,singleton_mean(values)):
        result={};late_fusion(result,pd.DataFrame({'preds':[value]}))
        assert actual==result['late_mean'][0]


def test_standard_question_entry_routes_joint_model_without_kc_expansion(tmp_path):
    class Model:
        model=torch.nn.Identity()
        def predict_one_step(self,data):return torch.tensor([[.10001,.90001],[.80002,.20001]])
    data={'smasks':torch.ones((2,2),dtype=torch.bool),'shft_rseqs':torch.tensor([[0.,1.],[1.,0.]]),'shft_qseqs':torch.tensor([[1,2],[3,4]]),'shft_cseqs':torch.tensor([[[0,1],[1,-1]],[[1,2],[0,-1]]])}
    meta={'orirow':torch.tensor([10,20]),'qidxs':torch.tensor([[1,2],[1,2]])}
    output=tmp_path/'native.tsv';aucs,accs=evaluate_question(Model(),[(data,meta)],'qikt_mamba',save_path=str(output))
    frame=pd.read_csv(output,sep='\t')
    assert aucs['late_mean']==1 and accs['late_mean']==1
    assert len(frame)==4 and frame.iloc[0].concepts=='0,1'
    assert not frame.duplicated(['orirow','qidx']).any()
