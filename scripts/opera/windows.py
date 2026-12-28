"""Independent validation windows after selection, never used for early stopping."""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
from pykt.preprocess.split_datasets import generate_window_sequences
from sklearn.metrics import roc_auc_score

from explain import save
from model import Opera, Questions
from prepare import digest
from train import check_window, evaluate, sequences


def audit(run):
    result = json.loads((run / "all_results.json").read_text())
    cfg = result["config"]
    for path, h in cfg["hashes"].items():
        if digest(Path(path)) != h:
            raise ValueError(f"changed input {path}")
    src = Path(cfg["src"])
    items = Path(cfg["items"])
    dst = run / "validation_window"
    if (dst / "all_results.json").exists():
        raise FileExistsError(dst)
    dst.mkdir(exist_ok=True)
    original = src / "train_valid_quelevel.csv"
    df = pd.read_csv(original, dtype=str)
    df = df[df.fold == str(cfg["fold"])].copy()
    if df.uid.duplicated().any():
        raise ValueError("non-unique UID")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "keyid2idx.json").symlink_to((src / "keyid2idx.json").resolve())
        df.to_csv(tmp / "test_quelevel.csv", index=False)
        windows = generate_window_sequences(df, list(df.columns), 200)
        windows.to_csv(tmp / "windows.csv", index=False)
        data = sequences(tmp, items, "windows.csv", cfg["fold"], "valid")
        table = Questions(
            items,
            Path(cfg["semantic"]) if cfg["semantic"] else None,
            cfg["mode"],
            cfg["hidden"],
            cfg["freeze"],
        )
        factory = Opera
        if cfg.get("variant"):
            from functools import partial
            from mech_model import Mechanism

            factory = partial(Mechanism, variant=cfg["variant"])
        model = factory(
            table, cfg["model"], cfg["hidden"], cfg["dropout"], cfg["fusion"]
        )
        model.load_state_dict(
            torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        )
        metrics, preds = evaluate(model, data, cfg["batch"], "cpu", True)
        check_window(tmp, items, preds)
    scores = {}
    for uid, records in preds.items():
        _, labels, p = zip(*records)
        if len(set(labels)) == 2:
            scores[uid] = float(roc_auc_score(labels, [round(v, 4) for v in p]))
    save(dst / "predictions.json", preds)
    save(dst / "scores.json", scores)
    result.update(
        metrics,
        split="validation_window",
        source_hash=digest(original),
        weights=digest(run / "best.pt"),
    )
    save(dst / "all_results.json", result)
    print(run.name, metrics, flush=True)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        audit(Path(r))
