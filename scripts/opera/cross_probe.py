"""Fit static, training-only item scores. No student trajectory is a model input."""

import numpy as np
from cross_stage import D, I, DATA, arms, read, save, digest
from cross_mechanism import breakdown
from train import sequences


def fit(x, count, correct):
    z = x.astype(np.float64)
    z /= np.maximum(1e-12, np.linalg.norm(z, axis=1, keepdims=True))
    z -= np.average(z, axis=0, weights=count)
    prior = correct.sum() / count.sum()
    coef = np.linalg.solve(
        z.T @ (count[:, None] * z) + np.eye(z.shape[1]), z.T @ (correct - count * prior)
    )
    return prior + z @ coef


def run():
    train = sequences(DATA, I, "train_valid_sequences_quelevel.csv", 0, "train")
    raw = read(D / "akt/id/validation_window/predictions.json")
    assert not set(raw).intersection(u for u, t, n in train)
    count = np.zeros(9292)
    correct = count.copy()
    exposure = count.copy()
    for _, t, n in train:
        q, y, m = t[:, :n].numpy()
        np.add.at(exposure, q, 1)
        mask = m.astype(bool)
        mask[0] = False
        np.add.at(count, q[mask], 1)
        np.add.at(correct, q[mask], y[mask])
    out = {}
    for k, v in arms.items():
        if v:
            p = v / "question_embeddings_overall.npy"
            assert digest(p) == read(v / "manifest.json")["sha256"]
            scores = fit(np.load(p), count, correct)
        else:
            scores = (correct + 5 * correct.sum() / count.sum()) / (count + 5)
        assert np.isfinite(scores).all()
        records = {
            u: [(q, y, float(scores[q])) for q, y, _ in a] for u, a in raw.items()
        }
        out[k] = breakdown(records, exposure)
        np.save(D / ("probe-" + k + ".npy"), scores)
        print(k, out[k]["auc"], out[k]["student"]["macro"], out[k]["zero"]["auc"])
    save(D / "probe.json", out)


if __name__ == "__main__":
    run()
