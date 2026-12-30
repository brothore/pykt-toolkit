"""Recompute the G9/C26 comparison from local window predictions, without training."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data/opera-review/c26")
AUC = "windowauclate_mean"


def read(path):
    return json.loads(path.read_text())


def scores(rows):
    positive, negative, personal, lengths = [], [], [], []
    wins = pairs = 0
    for uid in sorted(rows):
        pos, neg = [[round(p, 4) for _, y, p in rows[uid] if y == label]
                    for label in (1, 0)]
        positive.extend(pos)
        negative.extend(neg)
        if pos and neg:
            gaps = np.subtract.outer(pos, neg)
            w = (gaps > 0).sum() + 0.5 * (gaps == 0).sum()
            personal.append(w / gaps.size)
            lengths.append(len(rows[uid]))
            wins += w
            pairs += gaps.size
    neg = np.sort(negative)
    total = len(positive) * len(neg)
    correct = sum(np.searchsorted(neg, positive, side=s).sum()
                  for s in ("left", "right")) / 2
    assert (len(rows), len(personal), len(positive) + len(negative)) == (327, 219, 5063)
    assert (pairs, total) == (85880, 5179720)
    return (np.array(personal), np.array(lengths), correct / total,
            wins / pairs, (correct - wins) / (total - pairs))


def audit(model):
    result = []
    for arm in ("base", "base_rank"):
        folder = ROOT / model / arm / "validation_window"
        rows = read(folder / "predictions.json")
        keys = {u: [r[:2] for r in seq] for u, seq in rows.items()}
        if arm == "base":
            reference = keys
        assert keys == reference
        s, n, auc, within, between = scores(rows)
        m = read(folder / "all_results.json")
        assert m["split"] == "validation_window" and not m["config"]["test"]
        np.testing.assert_allclose(
            [auc, s.mean(), s.std(), np.ptp(s)],
            [m[AUC], m["macro"], m["std"], m["span"]], rtol=0, atol=1e-12)
        result.append((s, within, between))
        print(model, arm, m["epochs"], m["best_epoch"],
              *(f"{v:.6f}" for v in (m[AUC], m["macro"], m["std"], within, between)),
              sum(s == 0), sum(s == 1))
    diff = result[1][0] - result[0][0]
    indices = np.random.default_rng(26).integers(len(diff), size=(5000, len(diff)))
    print("up/down/tied", sum(diff > 0), sum(diff < 0), sum(diff == 0),
          "macro CI", np.quantile(diff[indices].mean(1), [.025, .975]).round(6),
          "n<10", sum(n < 10), round(diff[n < 10].mean(), 6),
          "n>=10", sum(n >= 10), round(diff[n >= 10].mean(), 6))
    for seed in range(42, 47):
        base, rank = [read(ROOT / "members" / model / t / str(seed) /
                           "validation_window" / "all_results.json")
                      for t in ("base", "base_rank")]
        assert rank["macro"] > base["macro"] and rank[AUC] < base[AUC]


if __name__ == "__main__":
    for name in ("akt", "dkt", "sakt", "simplekt", "dkvmn"):
        audit(name)
