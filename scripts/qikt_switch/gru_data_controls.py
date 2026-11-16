"""Compare extra-training/sampling controls on the original B0 fixed groups."""
import numpy as np
import pandas as pd
from prediction_progress import digest


def control_assessment(paired,control_sequence,pooled_candidate,pooled_control):
    p=paired[(paired.n>=20)&(paired.minority>=5)].sort_index()
    c=control_sequence.set_index('orirow') if 'orirow' in control_sequence else control_sequence
    if not set(p.index).issubset(c.index):raise ValueError('Matched control sequence identities differ')
    a=p.auc.to_numpy();b=c.loc[p.index,'auc'].to_numpy();order=np.argsort(p.baseline_auc.to_numpy(),kind='stable');n=len(p)
    weak=order[:int(np.ceil(.2*n))];strong=order[-int(np.ceil(.25*n)):];d=a-b
    changes=dict(fixed_B0_weak20=float(d[weak].mean()),fixed_B0_strong25=float(d[strong].mean()),macro=float(d.mean()),pooled=float(pooled_candidate-pooled_control),
        own_tail20=float(np.sort(a)[:len(weak)].mean()-np.sort(b)[:len(weak)].mean()),std=float(a.std()-b.std()),range=float(np.ptp(a)-np.ptp(b)))
    checks=dict(weak20_better=changes['fixed_B0_weak20']>0,strong_preserved=changes['fixed_B0_strong25']>=0,macro_preserved=changes['macro']>=0,
        pooled_preserved=changes['pooled']>=0,own_tail_preserved=changes['own_tail20']>=0,dispersion_not_both_worse=not(changes['std']>0 and changes['range']>0))
    return dict(deltas=changes,checks=checks,passed=all(checks.values()),groups='Frozen original B0 weakest20/strongest25; own tails separately resorted')
