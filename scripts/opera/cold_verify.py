"""Independent reload and transfer of the first passing cold intervention."""
import sys
from pathlib import Path
import numpy as np
from cold_start import first_prediction
from cold_eval import Evaluation,ROOT,source,valid,read,save,digest,parents,windows
from cold_first import predict as tree_predict
from cold_expert import inputs,align,train
import pickle
from full3_report import build

TAG='vote_flash'
GROUPS=[
('shrink20 shrink40 adjust','静态收缩20% 静态收缩40% 校正收缩'),
('short weighted prior_mix','短历史树 加权树 先验混合'),
('reciprocal linear firstonly','倒数递减 线性递减 首项加权树'),
('first_short first_pair first_extra','首项短历史树 首项双树 首项随机树混合'),
('sqrt_size sample_size retain','平方根分权 样本量分权 保留原方案'),
('repeat_seen one_short exposure','两次曝光门槛 单次用短历史树 按曝光量平滑'),
('mistake success surprise','错后用加权树 对后用加权树 按首答意外程度'),
('fallback fallback_tree agreement','分歧回退原方案 分歧回退加权树 按一致性收缩'),
('bridge brief bridge_weighted','短历史两步衔接 短历史一步衔接 加权两步衔接'),
('q_parent f_parent parents','保留Qwen主干 保留Flash主干 保留两主干'),
('dispute_q dispute_avg dispute_raw','分歧引入Qwen 分歧原方案与加权树 分歧直接用Qwen'),
('vote_tree vote_flash','分歧双源含加权树 分歧双源含Flash')]
LABEL={tag:f'C{i} {desc}' for i,(tags,desc) in enumerate(GROUPS,1) for tag,desc in zip(tags.split(),desc.split())}
assert len(LABEL)==35


def probabilities(e):
    data=inputs()
    (_,x),_,_,keys=data
    trees=[]
    for k in ['short','first_pair']:
        path=ROOT/(k+'.pkl')
        assert digest(path)==read(path.with_suffix('.json'))['sha']
        model=pickle.loads(path.read_bytes())
        assert model.n_iter_==(80 if k=='short' else 55)
        trees.append(align(e,keys,model.predict_proba(x)[:,1]))
    parents_p=[]
    for k in ['plain','base']:
        p=parents(e.name)[k]
        assert digest(p/'best.pt')==read(valid(p)/'all_results.json')['weights']
        parents_p.append(e.unpack(read(valid(p)/'predictions.json')))
    exposure=windows()[1][e.q]
    pred=first_prediction(e.idx+1,exposure,e.p,*parents_p,*trees)
    gate=(e.idx==0)&(exposure>0)
    assert np.array_equal(pred[~gate],e.p[~gate])
    disagreement=(trees[0]>.5)!=(trees[1]>.5)
    return pred,dict(eligible=int(sum(gate)),dispute=int(sum(gate&disagreement)),changed=int(sum(pred!=e.p)))


def verify(name):
    e=Evaluation(name)
    pred,usage=probabilities(e)
    out=ROOT/name
    if name!='akt':
        e.evaluate(TAG,pred,dict(code=digest(Path('cold_start.py')),tag=TAG))
    v=valid(out/TAG)
    stored=e.unpack(read(v/'predictions.json'))
    np.testing.assert_array_equal(pred,stored)
    if name=='akt':
        assert {p.name for p in out.iterdir() if (valid(p)/'gate.json').exists()}==set(LABEL)
        passed=[k for k in LABEL if read(valid(out/k)/'gate.json')['passed']]
        assert passed==[TAG]
    meta=read(v/'gate.json')
    print(name,usage,meta['delta'],flush=True)
    save(out/'replay.json',dict(usage,verified=len(pred),code=digest(Path('cold_start.py'))))
    paths={'base':source(name),**{k:out/k for k in (LABEL if name=='akt' else [TAG])}}
    report=out/'report'
    report.mkdir(exist_ok=True)
    build(report,list(paths),backbone=name,paths=paths,descriptions=dict(LABEL,base='G9 Qwen 主干和语义辅助模型'),
          reference='base',reference_title='固定冷启动前对照')


if __name__=='__main__':
    verify(sys.argv[1])
