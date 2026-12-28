"""CPU counterfactual replay. Keep windows and qids, erase only response distinctions."""

import sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from pykt.preprocess.split_datasets import generate_window_sequences
from cross_stage import D, I, DATA, arms, read, save, digest
from train import sequences, evaluate, check_window
from model import Opera, Questions


def windows():
    df = pd.read_csv(DATA / "train_valid_quelevel.csv", dtype=str)
    df = df[df.fold == "0"].copy()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "keyid2idx.json").symlink_to(DATA / "keyid2idx.json")
        df.to_csv(root / "test_quelevel.csv", index=False)
        generate_window_sequences(df, list(df.columns), 200).to_csv(
            root / "windows.csv", index=False
        )
        data = sequences(root, I, "windows.csv", 0, "valid")
    counts = np.zeros(9292, dtype=int)
    for _, t, n in sequences(DATA, I, "train_valid_sequences_quelevel.csv", 0, "train"):
        np.add.at(counts, t[0, :n].numpy(), 1)
    return data, counts


def breakdown(records, counts):
    rows = [
        (i, q, y, round(p, 4)) for i, r in enumerate(records.values()) for q, y, p in r
    ]
    uid, q, y, p = np.array(rows).T
    total = int(sum(y) * (len(y) - sum(y)))
    overall = roc_auc_score(y, p)
    result = dict(auc=float(overall), pairs=total)
    for name, group in [("student", uid), ("item", q)]:
        pairs = 0
        correct = 0.0
        macro = []
        for key in np.unique(group):
            z = group == key
            pos = p[z & (y == 1)]
            neg = np.sort(p[z & (y == 0)])
            n = len(pos) * len(neg)
            if n:
                v = (
                    sum(
                        np.searchsorted(neg, pos, side=s).sum()
                        for s in ("left", "right")
                    )
                    / 2
                )
                correct += v
                pairs += n
                macro.append(v / n)
        result[name] = dict(
            pairs=pairs,
            n=len(macro),
            macro=float(np.mean(macro)),
            same=float(correct / pairs),
            different=float((overall * total - correct) / (total - pairs)),
        )
    exposure = counts[q.astype(int)]
    for name, mask in [
        ("zero", exposure == 0),
        ("few", (exposure > 0) & (exposure <= 5)),
        ("many", exposure >= 6),
    ]:
        result[name] = dict(
            n=int(sum(mask)),
            positive=int(y[mask].sum()),
            auc=float(roc_auc_score(y[mask], p[mask]))
            if len(set(y[mask])) == 2
            else None,
        )
    return result


def run(name, keys):
    root = D / name
    data, counts = windows()
    for k in keys:
        d = root / k
        v = d / "validation_window"
        out = d / "mechanism.json"
        r = read(v / "all_results.json")
        cfg = r["config"]
        assert (
            r["weights"] == digest(d / "best.pt")
            and cfg["model"] == name
            and not cfg["test"]
        )
        identity = [
            r["weights"],
            digest(v / "predictions.json"),
            digest(Path(__file__)),
        ]
        if out.exists():
            assert read(out)["identity"] == identity
            continue
        raw = read(v / "predictions.json")
        real = breakdown(raw, counts)
        assert (
            abs(real["auc"] - r["windowauclate_mean"]) < 1e-12
            and abs(real["student"]["macro"] - r["macro"]) < 1e-12
        )
        table = Questions(Path(cfg["items"]), arms[k], cfg["mode"], 64)
        model = Opera(table, name)
        model.load_state_dict(
            torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        )
        model.eval()
        with torch.no_grad():
            emb = model.response.weight
            emb.copy_(emb.mean(0).expand_as(emb))
        metrics, neutral = evaluate(model, data, 64, "cpu", True)
        assert neutral.keys() == raw.keys()
        assert all(
            [list(x[:2]) for x in neutral[u]] == [x[:2] for x in raw[u]] for u in raw
        )
        save(d / "neutral.json", neutral)
        save(
            out,
            dict(identity=identity, observed=real, neutral=breakdown(neutral, counts)),
        )
        print(name, k, real["auc"], metrics["windowauclate_mean"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or list(arms))
