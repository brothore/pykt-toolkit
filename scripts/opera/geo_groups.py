"""Exploratory sequence length split, never used for model selection."""
from semantic_geo import ROOT, baseline, read, groups, write
import numpy as np


def diagnose(route, model):
    base = baseline(model, route) / "validation_window"
    ref = read(base/"scores.json")
    rec = read(base/"predictions.json")
    tags = [k for g in groups(route) for k in g]
    out = {}
    for k in tags:
        v = ROOT/route/model/k/"validation_window"
        if not (v/"all_results.json").exists():
            continue
        scores = read(v/"scores.json")
        assert ref.keys() == scores.keys()
        for short in (True, False):
            users = sorted(u for u in ref if (len(rec[u]) < 10)==short)
            diff = np.array([scores[u]-ref[u] for u in users])
            rng = np.random.default_rng(712)
            means = rng.choice(diff, (5000,len(diff))).mean(1)
            out[k+("_short" if short else "_long")] = dict(
                n=len(diff), delta=float(diff.mean()),
                ci=np.quantile(means,[0.025,0.975]).tolist(),
                gain=int(sum(diff>1e-12)), loss=int(sum(diff< -1e-12)))
    return out


if __name__ == "__main__":
    write(ROOT/"length.json",{r+"_"+n:diagnose(r,n) for r in ("direct","flash") for n in ("dkt","akt")})
