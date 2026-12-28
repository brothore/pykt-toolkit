"""Exploratory paired subgroup intervals, no use in selection."""

import sys
import numpy as np
from cross_stage import D, arms, read, save
from cross_report import PAIRS
from cross_mechanism import windows


def intervals(name):
    root = D / name
    _, counts = windows()
    p = read(root / "id/validation_window/predictions.json")
    u = sorted(p)
    q, y, _ = np.array([r for i in u for r in p[i]]).T
    q = q.astype(int)
    owner = np.repeat(np.arange(len(u)), [len(p[i]) for i in u])
    missing = set()
    for k in ("flash", "qwen"):
        missing.update(read(arms[k] / "data/no_q.json"))
    masks = {"cold": counts[q] == 0, "common": ~np.isin(q, list(missing))}
    assert masks["cold"].sum() == 713
    w = np.random.default_rng(42).multinomial(
        len(u), np.full(len(u), 1 / len(u)), size=5000
    )
    out = {}
    scores = {}
    for tag in arms:
        d = root / tag / "validation_window"
        pred = read(d / "predictions.json")
        assert all([r[:2] for r in p[i]] == [r[:2] for r in pred[i]] for i in u)
        s = read(d / "scores.json")
        a = np.array([s.get(i, 0) for i in u])
        m = np.array([i in s for i in u])
        assert m.sum() == 219
        z = np.array([round(r[2], 4) for i in u for r in pred[i]])
        scores[tag] = {"macro": (float(a[m].mean()), (w @ a) / (w @ m.astype(float)))}
        for k, mask in masks.items():
            own = owner[mask]
            group = np.unique(z[mask], return_inverse=True)[1]
            lab = y[mask]

            def auc(v):
                pos = np.bincount(group, weights=v * lab)
                neg = np.bincount(group, weights=v * (1 - lab))
                return pos @ (neg.cumsum() - 0.5 * neg) / (pos.sum() * neg.sum())

            scores[tag][k] = (
                float(auc(np.ones(len(lab)))),
                np.array([auc(row[own]) for row in w]),
            )
    lines = ["|比较|学生均值变化|未见题变化|共同覆盖目标变化|", "|---|---:|---:|---:|"]
    for a, b in PAIRS:
        if (a, b) not in [
            ("text", "id"),
            ("flash", "text"),
            ("guide-all", "flash"),
            ("guide-all", "perm"),
            ("guide-all", "plain-all"),
            ("guide-stem", "plain-stem"),
        ]:
            continue
        key = a + " − " + b
        out[key] = {}
        cols = []
        for k in ["macro", "cold", "common"]:
            x, i = scores[a][k]
            y0, j = scores[b][k]
            lo, hi = np.quantile(i - j, [0.025, 0.975])
            out[key][k] = [x - y0, lo, hi]
            cols.append(f"{x - y0:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append("|" + key + "|" + "|".join(cols) + "|")
    save(
        root / "subgroups.json",
        dict(n={k: int(v.sum()) for k, v in masks.items()}, values=out),
    )
    (root / "subgroups.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    intervals(sys.argv[1])
