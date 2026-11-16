"""Create wholly synthetic portable fixtures; never copy real study data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def make(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);rows=[];events=[];improved=[];rng=np.random.default_rng(42)
    for uid in range(12):
        y=np.asarray([(j+uid)%2 for j in range(25)]);q=[str((j+uid)%8) for j in range(25)]
        concepts=[str(j%3) if j%4 else str(j%3)+'_'+str((j+1)%3) for j in range(25)]
        rows.append(dict(uid=uid,fold=0 if uid>=4 else 1,questions=','.join(q),concepts=','.join(concepts),responses=','.join(map(str,y)),timestamps=','.join(str(j*60000*(uid+1)) for j in range(25))))
        if uid>=4:
            for j in range(1,25):
                score=float(np.clip(.35+.3*y[j]+rng.normal(0,.25),.001,.999))
                common=dict(orirow=uid,qidx=j,late_trues=int(y[j]),questions=','.join([q[j]]*len(concepts[j].split('_'))),concepts=concepts[j].replace('_',','))
                events.append({**common,'late_mean':score});improved.append({**common,'late_mean':.8 if y[j] else .2})
    pd.DataFrame(rows).to_csv(output/'raw.csv',index=False)
    pd.DataFrame(events).to_csv(output/'baseline.tsv',sep='\t',index=False);pd.DataFrame(improved).to_csv(output/'candidate.tsv',sep='\t',index=False)
    trials=[dict(id=tid,description=description,model='synthetic',family='合成演示',seed=42,epochs=0,selected_epoch=0,predictions=tid+'.tsv') for tid,description in [('baseline','合成含噪声分数，无训练'),('candidate','合成完美排序分数，仅用于验证工具，不是科学结果')]]
    manifest=dict(title='纯合成数据报告演示（不是研究结果）',scope=dict(dataset='synthetic',fold=0,split='diagnostic',evaluation_unit='question',context='合成25题序列',target_keys=['orirow','qidx'],min_targets=20,min_minority=5),raw_sequences='raw.csv',train_folds=[1],eval_folds=[0],trials=trials,sections=[dict(title='合成验证',baseline='baseline',trials=['baseline','candidate'])],analysis=dict(bootstrap=20,min_group_n=30),status_notes=['本目录完全由程序生成，不含真实用户数据。'])
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));return output/'manifest.json'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();print(make(a.output_dir))
