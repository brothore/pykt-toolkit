"""Deployment rule. Inputs contain no evaluation labels or student groups."""
import numpy as np


def first_prediction(history_count, train_exposure, usual, qwen, flash, early, first):
    """Fuse aligned probabilities. History count is observed, never future length."""
    n,seen,base,q,f,a,b=np.broadcast_arrays(history_count,train_exposure,usual,qwen,flash,early,first)
    if not all(np.isfinite(x).all() for x in (n,seen,base,q,f,a,b)):
        raise ValueError('Non-finite inputs')
    if any(np.any((x<0)|(x>1)) for x in (base,q,f,a,b)):
        raise ValueError('Expected probabilities')
    if any(np.any((x!=np.floor(x)) | (x<0)) for x in (n,seen)) or np.any(n==0):
        raise ValueError('Need at least one historical response and nonnegative training counts')
    experts=(a+b)*.5
    dispute=(a>.5)!=(b>.5)
    resolved=np.where(dispute,.75*experts+.125*(q+f),experts)
    return np.where((n==1)&(seen>0),resolved,base)
