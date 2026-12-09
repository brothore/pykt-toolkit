"""Canonical KT evaluation metrics: overall AUC, student-level macro AUC, std, range, and paired diagnostics."""
from __future__ import annotations

import math
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss


def round4_pykt(scores: np.ndarray) -> np.ndarray:
    """Exact pyKT native 4-decimal rounding (matching evaluate_model.late_fusion & singleton_mean)."""
    return np.asarray([round(float(v), 4) for v in scores], dtype=np.float64)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def compute_student_aucs(
    uids: np.ndarray,
    trues: np.ndarray,
    preds: np.ndarray,
    min_targets: int = 20,
    min_minority: int = 5,
) -> pd.DataFrame:
    """Compute per-student AUC and metadata for all students, tagging primary cohort."""
    df = pd.DataFrame({"uid": uids, "y": trues, "p": preds})
    rows = []
    for uid, g in df.groupby("uid", sort=True):
        y = g["y"].to_numpy(dtype=np.int64)
        p = g["p"].to_numpy(dtype=np.float64)
        n = len(y)
        pos = int(y.sum())
        neg = n - pos
        minority = min(pos, neg)
        two_class = minority >= 1
        auc = float(roc_auc_score(y, p)) if two_class else np.nan
        rows.append(
            {
                "uid": int(uid),
                "n": n,
                "pos": pos,
                "neg": neg,
                "minority": minority,
                "two_class": two_class,
                "primary": bool(n >= min_targets and minority >= min_minority),
                "auc": auc,
            }
        )
    return pd.DataFrame(rows).set_index("uid")


def summarize_predictions(
    uids: np.ndarray,
    trues: np.ndarray,
    preds_raw: np.ndarray,
    min_targets: int = 20,
    min_minority: int = 5,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute both exact float64 and pyKT-native round4 metrics on pooled & per-student levels."""
    uids = np.asarray(uids, dtype=np.int64)
    trues = np.asarray(trues, dtype=np.int64)
    preds_raw = np.asarray(preds_raw, dtype=np.float64)
    if not np.isfinite(preds_raw).all():
        raise ValueError("Non-finite predictions detected")
    if (preds_raw < 0.0).any() or (preds_raw > 1.0).any():
        raise ValueError("Predictions outside [0, 1]")

    preds_r4 = round4_pykt(preds_raw)

    pooled_raw = float(roc_auc_score(trues, preds_raw))
    pooled_r4 = float(roc_auc_score(trues, preds_r4))
    bce = float(log_loss(trues, np.clip(preds_raw, 1e-7, 1.0 - 1e-7)))
    brier = float(np.mean((preds_raw - trues) ** 2))
    z_std = float(safe_logit(preds_raw).std())

    seq_r4 = compute_student_aucs(uids, trues, preds_r4, min_targets, min_minority)
    seq_raw = compute_student_aucs(uids, trues, preds_raw, min_targets, min_minority)

    def _agg(seq_df: pd.DataFrame, mask_col: str) -> Dict[str, Any]:
        sub = seq_df[seq_df[mask_col]].sort_index()
        v = sub["auc"].to_numpy(dtype=np.float64)
        n = len(v)
        s = np.sort(v)
        t10 = max(1, int(math.ceil(n * 0.10)))
        t20 = max(1, int(math.ceil(n * 0.20)))
        t25 = max(1, int(math.ceil(n * 0.25)))
        return {
            "N": int(n),
            "macro_auc": float(v.mean()),
            "std_ddof0": float(v.std(ddof=0)),
            "std_ddof1": float(v.std(ddof=1)) if n > 1 else 0.0,
            "range": float(np.ptp(v)),
            "min_auc": float(s[0]),
            "max_auc": float(s[-1]),
            "min_uid": int(sub.index[int(np.argmin(v))]),
            "max_uid": int(sub.index[int(np.argmax(v))]),
            "range_without_min_and_max": float(s[-2] - s[1]) if n >= 4 else float(np.ptp(v)),
            "q05": float(np.quantile(v, 0.05)),
            "q25": float(np.quantile(v, 0.25)),
            "q50": float(np.quantile(v, 0.50)),
            "q75": float(np.quantile(v, 0.75)),
            "q95": float(np.quantile(v, 0.95)),
            "q95_minus_q05": float(np.quantile(v, 0.95) - np.quantile(v, 0.05)),
            "iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)),
            "bottom10_mean": float(s[:t10].mean()),
            "bottom20_mean": float(s[:t20].mean()),
            "top25_mean": float(s[-t25:].mean()),
        }

    summary = {
        "events": int(len(trues)),
        "total_students": int(len(seq_r4)),
        "two_class_students": int(seq_r4["two_class"].sum()),
        "windowauclate_mean": pooled_r4,
        "pooled_auc_raw": pooled_raw,
        "bce": bce,
        "brier": brier,
        "z_std": z_std,
        "primary_r4": _agg(seq_r4, "primary"),
        "primary_raw": _agg(seq_raw, "primary"),
        "all_two_class_r4": _agg(seq_r4, "two_class"),
    }
    return summary, seq_r4, seq_raw


def compare_paired(
    base_summary: Dict[str, Any],
    base_seq: pd.DataFrame,
    cand_summary: Dict[str, Any],
    cand_seq: pd.DataFrame,
    use_round4: bool = True,
    bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired student-level comparison with bootstrap 95% CI and variance decomposition."""
    b_sub = base_seq[base_seq["primary"]].sort_index()
    c_sub = cand_seq[cand_seq["primary"]].sort_index()
    if not b_sub.index.equals(c_sub.index):
        raise ValueError("Baseline and candidate primary student cohorts do not match")

    a = b_sub["auc"].to_numpy(dtype=np.float64)
    b = c_sub["auc"].to_numpy(dtype=np.float64)
    d = b - a
    n = len(a)
    order = np.argsort(a, kind="stable")
    t10 = max(1, int(math.ceil(n * 0.10)))
    t20 = max(1, int(math.ceil(n * 0.20)))
    t25 = max(1, int(math.ceil(n * 0.25)))
    w10, w20, s25 = order[:t10], order[:t20], order[-t25:]

    key_p = "primary_r4" if use_round4 else "primary_raw"
    key_pool = "windowauclate_mean" if use_round4 else "pooled_auc_raw"
    bm, cm = base_summary[key_p], cand_summary[key_p]

    # Exact variance identity: Var(b) - Var(a) = 2*Cov(a, d) + Var(d) (ddof=0)
    cov_ad = float(np.mean((a - a.mean()) * (d - d.mean())))
    var_d = float(np.var(d, ddof=0))
    var_diff = float(np.var(b, ddof=0) - np.var(a, ddof=0))

    rng = np.random.default_rng(seed)
    draws = np.empty((bootstrap, 4), dtype=np.float64)
    for i in range(bootstrap):
        idx = rng.integers(0, n, size=n)
        x, y = a[idx], b[idx]
        di = y - x
        mw = np.isin(idx, w10)
        ms = np.isin(idx, s25)
        draws[i, 0] = y.std(ddof=0) - x.std(ddof=0)
        draws[i, 1] = di.mean()
        draws[i, 2] = di[mw].mean() if mw.any() else np.nan
        draws[i, 3] = di[ms].mean() if ms.any() else np.nan

    ci = {
        name: [float(v) for v in np.nanquantile(draws[:, i], [0.025, 0.975])]
        for i, name in enumerate(["std_delta", "macro_delta", "fixed_bottom10_delta", "fixed_top25_delta"])
    }

    return {
        "N": int(n),
        "pooled_delta": float(cand_summary[key_pool] - base_summary[key_pool]),
        "macro_delta": float(cm["macro_auc"] - bm["macro_auc"]),
        "std_delta": float(cm["std_ddof0"] - bm["std_ddof0"]),
        "range_delta": float(cm["range"] - bm["range"]),
        "trimmed_range_delta": float(cm["range_without_min_and_max"] - bm["range_without_min_and_max"]),
        "q95_q05_delta": float(cm["q95_minus_q05"] - bm["q95_minus_q05"]),
        "own_bottom10_delta": float(cm["bottom10_mean"] - bm["bottom10_mean"]),
        "own_bottom20_delta": float(cm["bottom20_mean"] - bm["bottom20_mean"]),
        "fixed_bottom10_delta": float(d[w10].mean()),
        "fixed_bottom20_delta": float(d[w20].mean()),
        "fixed_top25_delta": float(d[s25].mean()),
        "improved": int((d > 1e-12).sum()),
        "worsened": int((d < -1e-12).sum()),
        "tied": int((np.abs(d) <= 1e-12).sum()),
        "worst_delta": float(d.min()),
        "best_delta": float(d.max()),
        "two_cov_base_delta": 2.0 * cov_ad,
        "var_delta": var_d,
        "var_diff_check": var_diff - (2.0 * cov_ad + var_d),
        "bootstrap_ci95": ci,
        "all_four_improved": bool(
            (cand_summary[key_pool] >= base_summary[key_pool])
            and (cm["macro_auc"] >= bm["macro_auc"])
            and (cm["std_ddof0"] < bm["std_ddof0"])
            and (cm["range"] < bm["range"])
        ),
    }


def fast_val_metrics(
    uids: np.ndarray,
    trues: np.ndarray,
    preds_raw: np.ndarray,
    min_targets: int = 20,
    min_minority: int = 5,
) -> Dict[str, float]:
    """Ultra-fast exact float64 pooled & primary-cohort student metrics for epoch validation (~0.05s)."""
    uids = np.asarray(uids, dtype=np.int64)
    trues = np.asarray(trues, dtype=np.int64)
    preds_raw = np.asarray(preds_raw, dtype=np.float64)

    pooled = float(roc_auc_score(trues, preds_raw))
    p_clip = np.clip(preds_raw, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(trues * np.log(p_clip) + (1 - trues) * np.log(1.0 - p_clip)))

    # Group via lexsort by uid (no pandas overhead!)
    order = np.argsort(uids, kind="mergesort")
    u_s = uids[order]
    y_s = trues[order]
    p_s = preds_raw[order]
    cuts = np.flatnonzero(np.diff(u_s)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(u_s)]))

    aucs = []
    for st, en in zip(starts, ends):
        n = en - st
        if n < min_targets:
            continue
        ys = y_s[st:en]
        pos = int(ys.sum())
        neg = n - pos
        if pos < min_minority or neg < min_minority:
            continue
        ps = p_s[st:en]
        # Exact Mann-Whitney U AUC with tie-averaging via rankdata-equivalent O(n log n)
        idx = np.argsort(ps, kind="mergesort")
        ps_ord = ps[idx]
        ys_ord = ys[idx]
        # Compute average ranks (1-based) handling ties
        n_f = len(ps_ord)
        ranks = np.empty(n_f, dtype=np.float64)
        i = 0
        while i < n_f:
            j = i + 1
            while j < n_f and ps_ord[j] == ps_ord[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            ranks[i:j] = avg_r
            i = j
        rank_sum_pos = ranks[ys_ord == 1].sum()
        auc = (rank_sum_pos - pos * (pos + 1) * 0.5) / (pos * neg)
        aucs.append(auc)

    aucs_arr = np.asarray(aucs, dtype=np.float64)
    return {
        "pooled": pooled,
        "macro": float(aucs_arr.mean()),
        "std": float(aucs_arr.std(ddof=0)),
        "range": float(np.ptp(aucs_arr)),
        "bce": bce,
    }


def format_metrics_line(tag: str, summary: Dict[str, Any]) -> str:
    p = summary["primary_r4"]
    return (
        f"{tag:30s} | overall={summary['windowauclate_mean']:.6f} (raw={summary['pooled_auc_raw']:.6f}) "
        f"| macro={p['macro_auc']:.6f} | std={p['std_ddof0']:.6f} | range={p['range']:.6f} "
        f"| trimR={p['range_without_min_and_max']:.6f} | q95-05={p['q95_minus_q05']:.6f} "
        f"| bot10={p['bottom10_mean']:.5f} | BCE={summary['bce']:.5f}"
    )
