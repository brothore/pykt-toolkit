"""Summarize all EquiKT experiments, paired comparisons, and calibrated logit ensembles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd

from scripts.equikt.metrics import summarize_predictions, compare_paired, safe_logit, format_metrics_line


def load_experiment_rows(root: Path) -> List[Dict[str, Any]]:
    rows = []
    for res_path in sorted(root.glob("*/results.json")):
        d = json.loads(res_path.read_text())
        exp_id = res_path.parent.name
        sel = d.get("selected_variant", "swa")
        block = d.get(sel, d.get("swa", d.get("best", {})))
        for proto in ["val_window", "val_full"]:
            if proto not in block:
                continue
            s = block[proto]
            p = s["primary_r4"]
            rows.append(
                {
                    "exp": exp_id,
                    "dataset": d["dataset"],
                    "fold": d["fold"],
                    "seed": d["seed"],
                    "variant": sel,
                    "proto": proto,
                    "epochs": f"{d['completed_epochs']}/{d['best_epoch']}",
                    "params_k": round(d.get("n_params", 0) / 1000, 1),
                    "overall_r4": s["windowauclate_mean"],
                    "overall_raw": s["pooled_auc_raw"],
                    "macro_r4": p["macro_auc"],
                    "std_r4": p["std_ddof0"],
                    "range_r4": p["range"],
                    "trimR_r4": p["range_without_min_and_max"],
                    "q95_05_r4": p["q95_minus_q05"],
                    "bot10_r4": p["bottom10_mean"],
                    "bot20_r4": p["bottom20_mean"],
                    "top25_r4": p["top25_mean"],
                    "bce": s["bce"],
                    "z_std": s["z_std"],
                }
            )
    return rows


def evaluate_logit_ensemble(
    pred_paths: List[Path],
    weights: List[float],
    tag: str = "ensemble",
) -> Tuple[Dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert len(pred_paths) == len(weights)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    base = np.load(pred_paths[0])
    uids = base["uids"]
    qidx = base["qidx"]
    trues = base["trues"]
    z_sum = weights[0] * safe_logit(base["preds"])

    for pth, w in zip(pred_paths[1:], weights[1:]):
        cur = np.load(pth)
        if not (np.array_equal(cur["uids"], uids) and np.array_equal(cur["qidx"], qidx) and np.array_equal(cur["trues"], trues)):
            # Align via lexsort if needed
            df0 = pd.DataFrame({"u": uids, "q": qidx})
            df1 = pd.DataFrame({"u": cur["uids"], "q": cur["qidx"], "p": cur["preds"], "y": cur["trues"]})
            m = df0.merge(df1, on=["u", "q"], how="inner")
            if len(m) != len(uids) or not np.array_equal(m["y"].to_numpy(), trues):
                raise ValueError(f"Alignment mismatch for {pth}")
            z_sum = z_sum + w * safe_logit(m["p"].to_numpy())
        else:
            z_sum = z_sum + w * safe_logit(cur["preds"])

    probs = 1.0 / (1.0 + np.exp(-np.clip(z_sum, -20.0, 20.0)))
    summary, seq_r4, _ = summarize_predictions(uids, trues, probs)
    print(format_metrics_line(tag, summary))
    return summary, seq_r4, uids, qidx, trues, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/root/pykt-toolkit/logs/equikt_rd"))
    ap.add_argument("--proto", type=str, default="val_window", choices=["val_window", "val_full", "both"])
    args = ap.parse_args()

    rows = load_experiment_rows(args.root)
    if not rows:
        print("No completed experiments found yet.")
        return
    df = pd.DataFrame(rows)
    if args.proto != "both":
        df = df[df["proto"] == args.proto]
    cols = ["exp", "dataset", "fold", "seed", "variant", "proto", "epochs", "overall_r4", "macro_r4", "std_r4", "range_r4", "trimR_r4", "q95_05_r4", "bot10_r4", "bce"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
