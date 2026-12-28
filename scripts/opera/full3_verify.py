"""Post-hoc paired cluster bootstrap and independent verification of the finite run."""

import csv
import hashlib
import zipfile
from decimal import Decimal

import numpy as np

from full3_report import F, read, runs, write
from full3_stage import digest


def check_zips():
    results = {}
    for name in ["flash", "qwen", "runs"]:
        path = F / (name + ".zip")
        with zipfile.ZipFile(path) as z:
            checks = z.read("SHA256SUMS").decode().splitlines()
            assert len(checks) + 1 == len(z.namelist())
            for line in checks:
                h, k = line.split("  ", 1)
                assert hashlib.sha256(z.read(k)).hexdigest() == h, k
            results[name] = dict(
                files=len(checks),
                hash=digest(path),
                responses=sum(k.endswith("/response.bin") for k in z.namelist()),
            )
    return results


def bootstrap(n=5000, output=None, pairs=None, paths=None, reference="id"):
    paths = paths or runs
    ref = read(paths[reference] / "validation_window/predictions.json")
    users = sorted(ref)
    assert len(users) == 327
    labels = np.array([r[1] for uid in users for r in ref[uid]])
    owner = np.repeat(np.arange(len(users)), [len(ref[u]) for u in users])
    assert len(owner) == 5063
    rng = np.random.default_rng(42)
    multiplicity = rng.multinomial(
        len(users), np.full(len(users), 1 / len(users)), size=n
    )
    auc = {}
    for tag, path in paths.items():
        d = path / "validation_window"
        pred = read(d / "predictions.json")
        assert set(users) == set(pred)
        assert all([r[:2] for r in pred[u]] == [r[:2] for r in ref[u]] for u in users)
        assert digest(path / "best.pt") == read(d / "all_results.json")["weights"]
        score = [round(r[2], 4) for uid in users for r in pred[uid]]
        _, group = np.unique(score, return_inverse=True)

        def weighted(w):
            pos = np.bincount(group, weights=w * labels)
            neg = np.bincount(group, weights=w * (1 - labels))
            return pos @ (neg.cumsum() - 0.5 * neg) / (pos.sum() * neg.sum())

        expected = read(d / "all_results.json")["windowauclate_mean"]
        assert abs(weighted(np.ones(len(owner))) - expected) < 1e-12
        auc[tag] = np.array([weighted(x[owner]) for x in multiplicity])
    np.savez_compressed(output or F / "report6" / "bootstrap.npz", **auc)
    out = {}
    for a, b in pairs or [
        ("flash", "qwen"),
        ("flash", "text"),
        ("qwen", "text"),
        ("flash-frozen", "frozen-text"),
        ("flash-frozen", "flash"),
        ("flash-frozen", "text"),
    ]:
        diff = auc[a] - auc[b]
        assert np.isfinite(diff).all()
        out[a + "_vs_" + b] = np.quantile(diff, [0.025, 0.975]).tolist()
    return dict(resamples=n, seed=42, unit="student", pooled_auc_delta_CI95=out)


def coverage():
    out = {}
    for tag in ["flash", "qwen"]:
        v = F / tag / "vectors"
        assert (
            digest(v / "question_embeddings_overall.npy")
            == read(v / "manifest.json")["sha256"]
        )
        missed = set(read(v / "data/no_q.json"))
        audit = read(F / tag / "validated/audit.json")
        assert missed == set(map(int, audit["missing"]))
        preds = read(runs[tag] / "validation_window/predictions.json")
        out[tag] = dict(
            valid=len(audit["hashes"]),
            missing=len(missed),
            truncated=read(v / "manifest.json")["truncated"],
            flagged=len(audit["flags"]),
            missing_targets=sum(
                int(q in missed) for seq in preds.values() for q, _, _ in seq
            ),
        )
    return out


def main():
    with (F / "flash/ledger.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 9391
    cost = sum(Decimal(r["USD"]) for r in rows)
    assert cost == Decimal(read(F / "flash/final-billing.json")["checks"][-1]["delta"])
    elapsed = sum(
        read(F / p / "completed.json")["end"] - read(F / p / "completed.json")["start"]
        for p in ["qwen", "flash-stage", "qwen-stage"]
    )
    assert elapsed < 64800
    output = dict(
        api_usd=str(cost),
        gpu_stage_hours=elapsed / 3600,
        coverage=coverage(),
        **bootstrap(),
        archives=check_zips(),
    )
    write(F / "report6" / "verification.json", output)
    print(output)


if __name__ == "__main__":
    main()
