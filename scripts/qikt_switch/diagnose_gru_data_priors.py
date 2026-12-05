"""CPU audits of empirical priors before the next bounded data iteration."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prediction_progress import atomic_json,digest


def wins(labels,scores):
    p=int(labels.sum());n=len(labels)-p
    return p*n,float(roc_auc_score(labels,scores))*p*n if p and n else 0.


def decomposition(frame):
    total_pairs,total_wins=wins(frame.late_trues.to_numpy(),frame.late_mean.to_numpy());inside_pairs=0;inside_wins=0
    for _,part in frame.groupby('orirow',sort=False):
        count,score=wins(part.late_trues.to_numpy(),part.late_mean.to_numpy());inside_pairs+=count;inside_wins+=score
    return dict(pooled_auc=total_wins/total_pairs,same_UID_pair_fraction=inside_pairs/total_pairs,same_UID_pair_weighted_auc=inside_wins/inside_pairs,
        different_UID_auc=(total_wins-inside_wins)/(total_pairs-inside_pairs),warning='Weighted positive-negative pairs differ from macro equal-UID AUC; exact tie-aware decomposition')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);plan=json.loads((root/'plan.json').read_text());cfg=json.loads((Path(plan['baseline_checkpoint'])/'config.json').read_text())['data_config'];raw_path=Path(cfg['dpath'])/cfg['train_valid_original_file_quelevel'];raw=pd.read_csv(raw_path);training=raw[raw.fold.isin([1,2,3,4])]
    total=Counter();correct=Counter()
    for row in training.itertuples():
        for q,y in zip(map(int,row.questions.split(',')),map(int,row.responses.split(','))):total[q]+=1;correct[q]+=y
    primary=pd.read_csv(root/'baseline_eval/orirow_auc.csv');primary=primary[(primary.n>=20)&(primary.minority>=5)].sort_values(['auc','orirow']);weak=set(primary.head(155).orirow);strong=set(primary.tail(155).orirow)
    baseline=pd.read_csv(root/'baseline_eval/window_predictions.tsv',sep='\t',dtype={'questions':str,'concepts':str});baseline=baseline.sort_values(['orirow','qidx']);detail=[]
    for uid,g in baseline.groupby('orirow',sort=False):
        if uid not in set(primary.orirow):continue
        y=g.late_trues.to_numpy();pred=g.late_mean.to_numpy();q=np.asarray([int(str(v).split(',')[0]) for v in g.questions]);prior=np.asarray([(correct[v]+2)/(total[v]+4) for v in q]);all_pairs,all_wins=wins(y,pred);within_pairs=0;within_wins=0
        for _,block in g.groupby((g.qidx//200),sort=False):
            count,score=wins(block.late_trues.to_numpy(),block.late_mean.to_numpy());within_pairs+=count;within_wins+=score
        d=dict(uid=int(uid),group='weak' if uid in weak else 'strong' if uid in strong else 'middle',n=len(g),minority=min(int(y.sum()),len(y)-int(y.sum())),auc=float(roc_auc_score(y,pred)),question_prior_auc=float(roc_auc_score(y,prior)),question_prior_std=float(prior.std()),correct_rate=float(y.mean()),cross_block_pair_fraction=1-within_pairs/all_pairs,
            within_block_auc=within_wins/within_pairs if within_pairs else None,cross_block_auc=(all_wins-within_wins)/(all_pairs-within_pairs) if all_pairs>within_pairs else None,
            score_one_fraction=float((pred==1).mean()),score_zero_fraction=float((pred==0).mean()),scores_per_target=len(np.unique(pred))/len(pred))
        for name,indices in [('odd',g.qidx.to_numpy()%2==1),('even',g.qidx.to_numpy()%2==0)]:
            ty=y[indices];d[name+'_auc']=float(roc_auc_score(ty,pred[indices])) if len(np.unique(ty))==2 else None;d[name+'_minority']=min(int(ty.sum()),len(ty)-int(ty.sum()))
        detail.append(d)
    table=pd.DataFrame(detail);table.to_csv(out/'sequence_diagnostics.csv',index=False);summaries={}
    for name,g in table.groupby('group'):
        summaries[name]=dict(N=len(g),mean_auc=float(g.auc.mean()),question_prior_mean_auc=float(g.question_prior_auc.mean()),prior_better_by_002=int((g.question_prior_auc-g.auc>=.02).sum()),mean_question_prior_std=float(g.question_prior_std.mean()),mean_minority=float(g.minority.mean()),mean_cross_block_pair_fraction=float(g.cross_block_pair_fraction.mean()),mean_within_block_auc=float(g.within_block_auc.mean()),mean_cross_block_auc=float(g.cross_block_auc.mean()),mean_score_one_fraction=float(g.score_one_fraction.mean()),mean_score_zero_fraction=float(g.score_zero_fraction.mean()),odd_even_auc_spearman=float(g[['odd_auc','even_auc']].corr(method='spearman').iloc[0,1]))
    halves=table[(table.odd_minority>=5)&(table.even_minority>=5)];tail=int(np.ceil(.2*len(halves)));left=set(halves.sort_values(['odd_auc','uid']).head(tail).uid);right=set(halves.sort_values(['even_auc','uid']).head(tail).uid)
    models={};pfiles={'B0':root/'baseline_eval/window_predictions.tsv','B_r3':root/'runs/B_r3/validation_window/window_predictions.tsv','R_r1':root/'runs/R_r1/validation_window/window_predictions.tsv','P_r3':root/'runs/P_r3/validation_window/window_predictions.tsv'}
    for name,path in pfiles.items():models[name]=decomposition(pd.read_csv(path,sep='\t',usecols=['orirow','late_trues','late_mean']))
    coarse=[]
    for path in sorted((root/'runs').glob('*/epoch_metrics.json')):
        metrics=json.loads(path.read_text());chosen=[m for m in metrics if m['selected']];best=max(metrics,key=lambda m:m['validation_auc']);selected=chosen[-1]
        coarse.append(dict(run=path.parent.name,maximum_logged_validation_auc=best['validation_auc'],epoch_of_max=best['epoch'],selected_epoch=selected['selected_epoch'],selected_auc=selected['best_validation_auc'],unselected_gap=best['validation_auc']-selected['best_validation_auc']))
    # The native batch order already places fragments of the same UID together.
    from pykt.datasets.que_data_loader import KTQueDataset
    ds=KTQueDataset(str(Path(cfg['dpath'])/cfg['train_valid_file_quelevel']),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={});counts=Counter(map(int,ds.dori['uid']));uids_with_cross=set();batches_with_cross=0
    for start in range(0,len(ds),32):
        batch=Counter(map(int,ds.dori['uid'][start:start+32]));present={u for u,c in batch.items() if c>=2};uids_with_cross.update(present);batches_with_cross+=bool(present)
    result=dict(summaries=summaries,pooled_pair_decomposition=models,odd_even=dict(eligible_UIDs=len(halves),tail_count=tail,weak_set_overlap=len(left&right),overlap_fraction=len(left&right)/tail,warning='Different subsequences; a low overlap may reflect composition/nonstationarity as well as sampling noise, not proof of pure estimator noise'),
        native_batch=dict(fragments=len(ds),training_UIDs=len(counts),UIDs_with_multiple_fragments=sum(c>=2 for c in counts.values()),UIDs_with_cross_fragment_cooccurrence=len(uids_with_cross),batches_with_cross_fragment_UIDs=batches_with_cross,total_batches=int(np.ceil(len(ds)/32)),reordering_needed=False),
        epoch_selection=coarse,inputs={str(p):digest(p) for p in [raw_path,*pfiles.values()]},limits='Question-only prior uses training statistics only; all group/position diagnostics are posthoc. Cross-block uses original absolute qidx//200, not a claim that evaluation windows reset there.')
    result['odd_even']['overall_spearman']=float(halves[['odd_auc','even_auc']].corr(method='spearman').iloc[0,1])
    result['odd_even']['conditional_correlations_warning']='Do not infer overall unreliability from correlations within full-AUC-selected tails: range restriction and selection can distort them.'
    import torch
    score_path=root/'shared/scores.pt';scores=torch.load(score_path,map_location='cpu',weights_only=True);mask=ds.dori['smasks'][:,1:]!=-1;dose={}
    for key in ['prefix','classes']:
        for alpha in [.1,.25,.5]:
            changes=[];positive_mass=0.;total_mass=0.
            for start in range(0,len(ds),32):
                m=mask[start:start+32];s=scores[key][start:start+32];w=1+alpha*(s if key=='prefix' else s-1);w=w/w[m].mean();changes.append(torch.abs(w[m]-1));labels=ds.dori['rseqs'][start:start+32,1:];positive_mass+=float(w[m&(labels==1)].sum());total_mass+=float(w[m].sum())
            values=torch.cat(changes);dose[f'{key}_{alpha}']=dict(mean_absolute_weight_change=float(values.mean()),fraction_over_10pct_change=float((values>.1).float().mean()),positive_weight_mass_fraction=positive_mass/total_mass)
    result['effective_weight_dose']=dose;result['inputs'][str(score_path)]=digest(score_path);result['tool_sha256']=digest(Path(__file__))
    atomic_json(out/'diagnosis.json',result);print(json.dumps(result,ensure_ascii=False)[:14000])


if __name__=='__main__':main()
