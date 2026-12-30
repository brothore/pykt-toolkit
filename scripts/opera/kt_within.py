"""Identify which pairs contribute to global AUC changes."""
from kt_results import *
from geo_check import audit_pairs

def decompose():
    rows=[]
    for model in NAMES:
        folder=C/'runs/42'/model
        b=audit_pairs(folder/'plain-all')
        share=b['within_pairs']/b['total_pairs']
        for t in TAGS:
            z=audit_pairs(folder/t)
            assert z['within_pairs']==b['within_pairs'] and z['total_pairs']==b['total_pairs']
            u,v=(z[k]-b[k] for k in ['within_auc','between_auc'])
            assert abs(share*u+(1-share)*v-(z[A]-b[A]))<1e-12
            rows.append(dict(model=model,tag=t,within_pairs=z['within_pairs'],total_pairs=z['total_pairs'],within_share=share,within_auc=z['within_auc'],between_auc=z['between_auc'],within_change=u,between_change=v,global_contribution_within=u*share,global_contribution_between=v*(1-share)))
    with (C/'pairs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':decompose()
