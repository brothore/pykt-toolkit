"""C18 paired analysis over fixed out-of-fold predictions."""
import csv
from sklearn.metrics import log_loss
from cold_interval import draw_auc
from cold_views_fit import C, NAMES, read, digest, auc, out, np
from pathlib import Path

LABEL=dict(zip(NAMES,['原整题','旧通用指令','认知操作','阅读与计算负担','重排正确项和干扰项','误区指令与重排','三视角均值','原整题与三视角融合','原整题与题干融合','指令向量差分融合']))

def evaluate():
    tables=[]; pairs=[]; boot={}; people={}; folds={}; metric={}
    for k in NAMES:
        data=[]
        for i in range(5):
            f=C/'runs'/k/f'fold{i}.npz'
            assert read(f.with_suffix('.json'))['pred']==digest(f)
            z=np.load(f); ref=np.load(out/f'strict{i}.npz')
            np.testing.assert_array_equal(z['rows'],ref['rows'])
            if k==NAMES[0]: np.testing.assert_array_equal(z['pred'],ref['direct'])
            data.append((z['rows'],z['pred']))
        folds[k]=[]
        for i,(rows,v) in enumerate(data+[tuple(np.concatenate(t) for t in zip(*data))]):
            y=rows[:,3].astype(int)
            a=np.array([round(float(t),4) for t in v])
            us,idx=np.unique(rows[:,0],return_inverse=True)
            vals=[]
            for j in range(len(us)):
                b=a[idx==j]; mask=y[idx==j].astype(bool)
                if mask.any() and not mask.all():
                    d=b[mask,None]-b[~mask]
                    vals.append(((d>0)+.5*(d==0)).mean())
            m=np.array(vals)
            row=dict(arm=k,fold=i if i<5 else 'pooled',n=len(y),students=len(us),eligible=len(m),auc=auc(y,v),bce=log_loss(y,a),acc=((a>=.5)==y).mean(),macro=m.mean(),std=m.std(),span=np.ptp(m),zero=sum(m==0),one=sum(m==1))
            tables.append(row)
            if i<5:folds[k].append(row['auc'])
            else:
                assert (len(us),len(m),len(y))==(1634,914,6803)
                if k==NAMES[0]:
                    draws=np.random.default_rng(42).multinomial(len(us),np.full(len(us),1/len(us)),size=3000)
                boot[k]=draw_auc(y,v,idx,draws)
                people[k]=m
                metric[k]=row
    for k,b in [(k,NAMES[0]) for k in NAMES[1:]]+[('trap','clean')]:
        delta=boot[k]-boot[b]; d=people[k]-people[b]
        lo,hi,cl,ch=np.quantile(delta,[.025,.975,.025/9,1-.025/9])
        wins=sum(np.array(folds[k])>folds[b])
        a,r=metric[k],metric[b]
        ok=b==NAMES[0] and wins>=4 and cl>0 and a['bce']<=r['bce'] and a['macro']>=r['macro'] and a['std']<=r['std'] and a['span']<=r['span']
        pairs.append(dict(arm=k,ref=b,gain=a['auc']-r['auc'],wins=wins,low=lo,high=hi,adj_low=cl,adj_high=ch,up=sum(d>0),down=sum(d<0),tied=sum(d==0),candidate=bool(ok)))
    for name,rows in [('metrics',tables),('pairs',pairs)]:
        with (C/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    np.savez(C/'bootstrap.npz',**boot)
    with (C/'summary.md').open('w') as f:
        print('# C18 整题向量的九种前端对照\n\n九章三年级开发集，第 2 至 6 题，共 1,634 人、6,803 个目标。914 人有两类标签，另 720 人仅贡献汇集指标。个人 AUC 极差均为 1。所有行采用相同五折、严格前缀、80 轮树、seed 42。此处为短历史树的折外汇集 AUC，不是完整 KT 窗口指标。\n',file=f)
        print('|前端|汇集 AUC|BCE|ACC|个人均值|标准差|零分/满分|\n|---|---:|---:|---:|---:|---:|---:|',file=f)
        for k,a in metric.items():
            print('|'+LABEL[k]+'|'+'|'.join(f'{a[j]:.6f}' for j in ['auc','bce','acc','macro','std'])+f"|{a['zero']}/{a['one']}|",file=f)
        print('\n|前端|对照|增量|胜出折数|95% 区间|校正区间|改善/下降/持平|达标|\n|---|---|---:|---:|---|---|---|---|',file=f)
        for p in pairs:
            print('|{}|{}|{:+.6f}|{}|[{:.6f}, {:.6f}]|{}|{}/{}/{}|{}|'.format(LABEL[p['arm']],LABEL[p['ref']],p['gain'],p['wins'],p['low'],p['high'],'[{:.6f}, {:.6f}]'.format(p['adj_low'],p['adj_high']) if p['ref']==NAMES[0] else '探索',p['up'],p['down'],p['tied'],'是' if p['candidate'] else '否'),file=f)
        print('\n按学生配对重采样 3,000 次。九次主比较使用 Bonferroni 校正，末行为诊断。区间以已拟合模型为条件，未包含重复开发选模的不确定性。正式测试未打分。',file=f)
        print(Path('cold_views.md').read_text(),file=f)
if __name__=='__main__':evaluate()
