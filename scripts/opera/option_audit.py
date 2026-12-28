"""Post-hoc paired cold targets and graph diagnostics, no validation in retrieval."""

import sys
from pathlib import Path
import numpy as np
from option_run import inputs, baseline, read, write, digest, F, compare, A, B, PAIRS
from cross_mechanism import windows


def guided(name):
    return F.parent / (
        "embed1/runs/guide-all" if name == "dkt" else "cross1/akt/guide-all"
    )


def audit(name, route):
    root, bank, source = inputs(route)
    _, counts = windows()
    raw = read(bank / "items.json")
    kc = [set(z["kcs"]) for z in raw]
    graphs = {}
    paths = {"base": baseline(name, route)}
    for k in A + B:
        if not (root / name / k / "validation_window/all_results.json").exists():
            continue
        paths[k] = root / name / k
        if k not in B:
            continue
        g = np.load(root / k / "neighbors.npy")
        assert (
            digest(root / k / "neighbors.npy")
            == read(root / k / "manifest.json")["graph"]
        )
        keep = np.flatnonzero(g[:, 0] >= 0)
        match = [bool(kc[i] & kc[j]) for i in keep for j in g[i]]
        graphs[k] = dict(
            kc_overlap=float(np.mean(match)),
            seen=float(np.mean(counts[g[keep]] > 0)),
            n=len(match),
        )
    if route == "direct":
        paths["guided"] = guided(name)
    p = read(paths["base"] / "validation_window/predictions.json")
    u = sorted(p)
    q, y, _ = np.array([r for i in u for r in p[i]]).T
    owner = np.repeat(np.arange(len(u)), [len(p[i]) for i in u])
    mask = counts[q.astype(int)] == 0
    assert mask.sum() == 713
    w = np.random.default_rng(42).multinomial(
        len(u), np.full(len(u), 1 / len(u)), size=5000
    )
    output = {}
    values = {}
    for k, d in paths.items():
        v = d / "validation_window"
        r = read(v / "all_results.json")
        assert (
            r["weights"] == digest(d / "best.pt")
            and r["split"] == "validation_window"
            and r["config"]["model"] == name
        )
        assert (
            r["config"]["fold"] == 0
            and r["config"]["seed"] == 42
            and not r["config"]["test"]
        )
        if k in A + B:
            assert all(digest(Path(f)) == h for f, h in r["config"]["hashes"].items())
        pred = read(v / "predictions.json")
        assert pred.keys() == p.keys() and all(
            [a[:2] for a in pred[i]] == [a[:2] for a in p[i]] for i in u
        )
        scores = np.array([round(row[2], 4) for i in u for row in pred[i]])
        subset = {"cold": mask}
        if route == "direct" and k in ("base", "guided", "option"):
            subset["all"] = np.ones(len(y), bool)
        values[k] = {}
        for group, ix in subset.items():
            label = y[ix]
            who = owner[ix]
            bucket = np.unique(scores[ix], return_inverse=True)[1]

            def auc(weight):
                pos = np.bincount(bucket, weights=weight * label)
                neg = np.bincount(bucket, weights=weight * (1 - label))
                return pos @ (neg.cumsum() - 0.5 * neg) / (pos.sum() * neg.sum())

            observed = float(auc(np.ones(len(label))))
            if group == "all":
                assert abs(observed - r["windowauclate_mean"]) < 1e-12
            values[k][group] = (observed, np.array([auc(row[who]) for row in w]))
        output[k] = {
            key: r[key]
            for key in [
                "epochs",
                "best_epoch",
                "macro",
                "std",
                "span",
                "windowauclate_mean",
                "single_brier",
            ]
        }
        output[k]["cold"] = values[k]["cold"][0]
    comparisons = {}
    for a, b in (
        PAIRS + [(k, "base") for k in paths if k != "base"] + [("option", "guided")]
    ):
        if not {a, b}.issubset(paths):
            continue
        result = compare(paths[b] / "validation_window", paths[a] / "validation_window")
        del result["students"]
        for group in values[a].keys() & values[b].keys():
            x, s = values[a][group]
            z, t = values[b][group]
            result[group] = [x - z, *np.quantile(s - t, [0.025, 0.975]).tolist()]
        comparisons[a + "_vs_" + b] = result
    write(
        root / name / "audit.json",
        dict(graphs=graphs, scores=output, pairs=comparisons),
    )


if __name__ == "__main__":
    audit(*sys.argv[1:])
