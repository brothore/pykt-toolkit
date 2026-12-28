"""Recompute development metrics by pair counting and audit training evidence."""
import csv
import re
import math
import torch
import numpy as np
from semantic_geo import ROOT, groups, baseline, read, digest, inputs, DATA
from train import sequences


def audit_pairs(folder):
    v = folder / "validation_window"
    r = read(v / "all_results.json")
    rec = read(v / "predictions.json")
    assert not r["config"]["test"] and r["split"] == "validation_window"
    pos, neg, student = [], [], []
    wins = pairs = 0
    for uid, seq in rec.items():
        a, b = [[round(p, 4) for _, y, p in seq if y == label] for label in (1, 0)]
        pos.extend(a)
        neg.extend(b)
        if a and b:
            delta = np.subtract.outer(a, b)
            score = (delta > 0).sum() + (delta == 0).sum() * 0.5
            wins += score
            pairs += delta.size
            student.append((len(seq), score / delta.size))
    neg = np.sort(neg)
    total = len(pos) * len(neg)
    right = sum(np.searchsorted(neg, pos, side=s).sum() for s in ("left","right"))/2
    n, auc = np.array(student).T
    assert (len(rec), len(n), len(neg)+len(pos)) == (327,219,5063)
    metrics = dict(windowauclate_mean=right/total, macro=auc.mean(),
                   std=auc.std(), span=np.ptp(auc))
    for key, val in metrics.items():
        assert abs(val-r[key]) < 1e-12
    return dict(epochs=r["epochs"], best=r["best_epoch"], **metrics,
                within_pairs=pairs, total_pairs=total, within_auc=wins/pairs,
                between_auc=(right-wins)/(total-pairs), short=int(sum(n<10)),
                short_auc=auc[n<10].mean(), long_auc=auc[n>=10].mean())


def check(route, name):
    d = ROOT / route
    logs = (d / f"run-{name}.log").read_text().splitlines()
    data = sequences(DATA, inputs(route)[1], "train_valid_sequences_quelevel.csv", 0, "train")
    rows = [dict(route=route, model=name, variant="base", **audit_pairs(baseline(name,route)))]
    for group in groups(route):
        for k in group:
            path = d / name / k
            stats = audit_pairs(path)
            r = read(path / "validation_window/all_results.json")
            z = torch.load(path / "last.pt", map_location="cpu", mmap=True, weights_only=False)
            assert z["cfg"] == r["config"] and z["epoch"] == r["epochs"]
            assert z["at"] == r["best_epoch"] and z["cuda"] is not None
            assert digest(path / "best.pt") == r["weights"]
            start, = [j for j,l in enumerate(logs) if "'train.py'" in l and str(path) in l]
            end = next(j for j,l in enumerate(logs) if "'windows.py'" in l and str(path) in l)
            ep = [int(l.split()[0]) for l in logs[start:end] if re.match(r"^\d+ \{'auc':",l)]
            assert ep == list(range(1,z["epoch"]+1))
            steps = {int(v["step"].item()) for v in z["optimizer"]["state"].values()}
            assert steps == {len(ep)*math.ceil(len(data)/z["cfg"]["batch"])}
            rows.append(dict(route=route, model=name, variant=k, **stats,
                             steps=steps.pop(), pid=logs[start].split()[1],
                             seconds=float(logs[end].split()[0])-float(logs[start].split()[0]),
                             sha256=r["weights"]))
            del z
            if k != "sham" and read(path / "validation_window/vs-ref.json")["passed"]:
                break
    return rows


if __name__ == "__main__":
    rows = []
    for route in ("direct","flash"):
        for name in ("dkt","akt"):
            rows.extend(check(route, name))
    with (ROOT / "audit.csv").open("x") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows)-4, sum(r["epochs"] for r in rows if "steps" in r),
          sum(r.get("steps",0) for r in rows))
