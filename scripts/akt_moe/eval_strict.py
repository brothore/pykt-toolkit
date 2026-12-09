"""Fast, bit-exact strict-causal question-level evaluator and MoE routing analyzer.

Evaluates any AKT or AKTMoE model strictly causally on question-level CSVs
(``train_valid_quelevel.csv`` for dev folds, ``test_quelevel.csv`` for frozen
formal test):
  - Current question responses NEVER enter history, even across multiple KCs of
    the same question.
  - Uses a single prefix forward pass for positions < window_len (first KC of
    each question) and batched single-target sliding windows ONLY for secondary
    KCs of multi-KC questions and tail positions >= window_len — mathematically
    bit-exact identical to per-target ``CausalReferenceWindows``, yet ~5-10x
    faster.
  - Reports Overall AUC (both exact float64 and pyKT-native round4
    ``windowauclate_mean``), BCE, Brier, student-level Macro AUC, Std (ddof=0),
    Range, Trimmed Range, q95-q05, Bottom-10%/20%, Top-25%, paired bootstrap
    95% CIs, exact variance decomposition, and MoE routing specialization stats.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset


def round4_pykt(scores: np.ndarray) -> np.ndarray:
    return np.asarray([round(float(v), 4) for v in scores], dtype=np.float64)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


class _PrefixBatchDataset(Dataset):
    """One prefix slice [:min(M, window_len)] per student."""

    def __init__(self, expanded_rows: List[Dict[str, Any]], window_len: int = 200):
        self.rows = expanded_rows
        self.window_len = window_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        exp = self.rows[idx]["expanded"]
        size = min(len(exp), self.window_len)
        q = np.zeros(self.window_len, dtype=np.int64)
        c = np.zeros(self.window_len, dtype=np.int64)
        r = np.zeros(self.window_len, dtype=np.int64)
        q[:size] = exp[:size, 0]
        c[:size] = exp[:size, 1]
        r[:size] = exp[:size, 2]
        return torch.from_numpy(q), torch.from_numpy(c), torch.from_numpy(r), idx


class _SingleTargetWindowDataset(Dataset):
    """Single-target strict causal sliding windows for secondary KCs & tail steps."""

    def __init__(
        self,
        expanded_rows: List[Dict[str, Any]],
        targets: List[Tuple[int, int, int]],
        window_len: int = 200,
    ):
        self.rows = expanded_rows
        self.targets = targets  # (row_idx, qidx, kc)
        self.window_len = window_len

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        row_idx, qidx, kc = self.targets[index]
        row = self.rows[row_idx]
        stop = row["starts"][qidx]
        hist_start = max(0, stop - self.window_len + 1)
        hist = row["expanded"][hist_start:stop]
        hist_len = len(hist)
        size = hist_len + 1

        q = np.zeros(self.window_len, dtype=np.int64)
        c = np.zeros(self.window_len, dtype=np.int64)
        r = np.zeros(self.window_len, dtype=np.int64)
        if hist_len > 0:
            q[:hist_len] = hist[:, 0]
            c[:hist_len] = hist[:, 1]
            r[:hist_len] = hist[:, 2]
        # Current target KC appended with dummy response 0 (never read causally)
        q[hist_len] = row["q"][qidx]
        c[hist_len] = kc
        r[hist_len] = 0
        return (
            torch.from_numpy(q),
            torch.from_numpy(c),
            torch.from_numpy(r),
            size - 1,
            index,
        )


def parse_raw_quelevel_for_akt(
    raw_df: pd.DataFrame, window_len: int = 200
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int]], List[Tuple[int, int, int, int]]]:
    """Expand question-level dataframe into prefix targets and single-window targets."""
    if not raw_df["uid"].is_unique:
        raise ValueError("Expected unique UIDs in question-level dataframe")

    rows: List[Dict[str, Any]] = []
    # prefix_queries: (row_idx, qidx, kc, pos_in_prefix)
    prefix_queries: List[Tuple[int, int, int, int]] = []
    # single_targets: (row_idx, qidx, kc)
    single_targets: List[Tuple[int, int, int]] = []

    for row in raw_df.itertuples(index=False):
        q = np.fromstring(str(row.questions), sep=",", dtype=np.int64)
        r = np.fromstring(str(row.responses), sep=",", dtype=np.int64)
        concepts = [list(map(int, c_str.split("_"))) for c_str in str(row.concepts).split(",")]
        if len(q) != len(r) or len(r) != len(concepts):
            raise ValueError(f"Alignment error for uid={row.uid}")
        if not np.isin(r, [0, 1]).all():
            raise ValueError(f"Non-binary response for uid={row.uid}")

        expanded = []
        starts = []
        for i, cs in enumerate(concepts):
            if not cs or min(cs) < 0:
                raise ValueError(f"Missing target concepts for uid={row.uid}, qidx={i}")
            starts.append(len(expanded))
            for kc in cs:
                expanded.append((q[i], kc, r[i]))
        exp_arr = np.asarray(expanded, dtype=np.int64)

        row_idx = len(rows)
        rows.append(
            {
                "uid": int(row.uid),
                "q": q,
                "r": r,
                "c": concepts,
                "expanded": exp_arr,
                "starts": starts,
            }
        )

        for qidx in range(1, len(q)):
            st = starts[qidx]
            cs = concepts[qidx]
            for k_i, kc in enumerate(cs):
                if k_i == 0 and st < window_len:
                    # Strictly causal: all positions < st belong to questions < qidx!
                    prefix_queries.append((row_idx, qidx, kc, st))
                else:
                    # Secondary KC on same question OR position >= window_len:
                    # run independent sliding window ending strictly before st.
                    single_targets.append((row_idx, qidx, kc))

    return rows, prefix_queries, single_targets


@torch.no_grad()
def evaluate_strict_questions(
    model: torch.nn.Module,
    raw_df: pd.DataFrame,
    device: torch.device,
    window_len: int = 200,
    batch_size: int = 512,
    collect_moe_diag: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run strict causal question-level inference and collect MoE routing diagnostics."""
    was_training = model.training
    model.eval()

    rows, prefix_queries, single_targets = parse_raw_quelevel_for_akt(raw_df, window_len)
    is_moe = hasattr(model, "get_moe_diagnostics") and collect_moe_diag

    # Map row_idx -> list of (qidx, kc, pos)
    row_to_prefix: Dict[int, List[Tuple[int, int, int]]] = {}
    for row_idx, qidx, kc, pos in prefix_queries:
        row_to_prefix.setdefault(row_idx, []).append((qidx, kc, pos))

    # Accumulators for (uid, qidx) -> sum_pred, count, label, q
    # Index each (row_idx, qidx) sequentially for fast numpy accumulation
    row_offsets = []
    total_q_targets = 0
    for row in rows:
        row_offsets.append(total_q_targets)
        total_q_targets += len(row["q"]) - 1

    pred_sum = np.zeros(total_q_targets, dtype=np.float64)
    pred_cnt = np.zeros(total_q_targets, dtype=np.int64)
    uids_arr = np.zeros(total_q_targets, dtype=np.int64)
    qidx_arr = np.zeros(total_q_targets, dtype=np.int64)
    label_arr = np.zeros(total_q_targets, dtype=np.int64)
    for r_i, row in enumerate(rows):
        off = row_offsets[r_i]
        n_t = len(row["q"]) - 1
        uids_arr[off : off + n_t] = row["uid"]
        qidx_arr[off : off + n_t] = np.arange(1, len(row["q"]), dtype=np.int64)
        label_arr[off : off + n_t] = row["r"][1:]

    # MoE routing accumulators aligned to prefix + single-target queries
    ffn_w_sum_per_layer: Optional[List[np.ndarray]] = None
    ffn_ent_sum_per_layer: Optional[List[float]] = None
    ffn_tok_cnt = 0
    head_w_sum: Optional[np.ndarray] = None
    head_ent_sum = 0.0
    head_tok_cnt = 0
    decay_w_sum: Optional[np.ndarray] = None
    decay_tok_cnt = 0

    # Per-student average head / FFN routing weights (on all evaluated targets!)
    stu_ffn_sum: Dict[int, np.ndarray] = {}
    stu_ffn_cnt: Dict[int, int] = {}
    stu_head_sum: Dict[int, np.ndarray] = {}
    stu_head_cnt: Dict[int, int] = {}

    def _accumulate_moe(
        diag: Dict[str, Any],
        batch_indices: List[Tuple[int, int, int]],  # (b_pos, seq_pos, uid)
    ):
        nonlocal ffn_w_sum_per_layer, ffn_ent_sum_per_layer, ffn_tok_cnt
        nonlocal head_w_sum, head_ent_sum, head_tok_cnt
        nonlocal decay_w_sum, decay_tok_cnt

        if not batch_indices:
            return
        b_idx = torch.tensor([x[0] for x in batch_indices], dtype=torch.long)
        t_idx = torch.tensor([x[1] for x in batch_indices], dtype=torch.long)
        u_list = [x[2] for x in batch_indices]

        ffn_ws = diag.get("ffn_weights", [])
        if ffn_ws:
            if ffn_w_sum_per_layer is None:
                ffn_w_sum_per_layer = [np.zeros(w.size(-1), dtype=np.float64) for w in ffn_ws]
                ffn_ent_sum_per_layer = [0.0 for _ in ffn_ws]
            layer_avg = None
            for li, w_t in enumerate(ffn_ws):
                sel = w_t[b_idx.to(w_t.device), t_idx.to(w_t.device)].float().cpu().numpy()
                ffn_w_sum_per_layer[li] += sel.sum(axis=0)
                ent = -(sel * np.log(np.clip(sel, 1e-8, 1.0))).sum(axis=-1)
                ffn_ent_sum_per_layer[li] += float(ent.sum())
                layer_avg = sel if layer_avg is None else (layer_avg + sel)
            layer_avg = layer_avg / float(len(ffn_ws))
            ffn_tok_cnt += len(batch_indices)
            for k_i, uid in enumerate(u_list):
                if uid not in stu_ffn_sum:
                    stu_ffn_sum[uid] = layer_avg[k_i].astype(np.float64).copy()
                    stu_ffn_cnt[uid] = 1
                else:
                    stu_ffn_sum[uid] += layer_avg[k_i]
                    stu_ffn_cnt[uid] += 1

        head_w = diag.get("head_weights", None)
        if head_w is not None:
            sel = head_w[b_idx.to(head_w.device), t_idx.to(head_w.device)].float().cpu().numpy()
            if head_w_sum is None:
                head_w_sum = np.zeros(sel.shape[-1], dtype=np.float64)
            head_w_sum += sel.sum(axis=0)
            ent = -(sel * np.log(np.clip(sel, 1e-8, 1.0))).sum(axis=-1)
            head_ent_sum += float(ent.sum())
            head_tok_cnt += len(batch_indices)
            for k_i, uid in enumerate(u_list):
                if uid not in stu_head_sum:
                    stu_head_sum[uid] = sel[k_i].astype(np.float64).copy()
                    stu_head_cnt[uid] = 1
                else:
                    stu_head_sum[uid] += sel[k_i]
                    stu_head_cnt[uid] += 1

        decay_ws = diag.get("decay_weights", [])
        if decay_ws:
            # Average over layers and heads -> (N, K)
            d_avg = None
            for dw in decay_ws:
                sel = dw[b_idx.to(dw.device), t_idx.to(dw.device)].float().mean(dim=1).cpu().numpy()
                d_avg = sel if d_avg is None else (d_avg + sel)
            d_avg = d_avg / float(len(decay_ws))
            if decay_w_sum is None:
                decay_w_sum = np.zeros(d_avg.shape[-1], dtype=np.float64)
            decay_w_sum += d_avg.sum(axis=0)
            decay_tok_cnt += len(batch_indices)

    # Pass 1: Batched prefix passes (one window per student!)
    prefix_ds = _PrefixBatchDataset(rows, window_len=window_len)
    prefix_loader = DataLoader(prefix_ds, batch_size=min(batch_size, 256), shuffle=False, num_workers=0)
    for q_b, c_b, r_b, row_idx_b in prefix_loader:
        q_d = q_b.to(device, non_blocking=True)
        c_d = c_b.to(device, non_blocking=True)
        r_d = r_b.to(device, non_blocking=True)
        preds, _ = model(c_d, r_d, q_d)
        preds_np = preds.float().cpu().numpy()

        moe_positions: List[Tuple[int, int, int]] = []
        for b_i, r_idx in enumerate(row_idx_b.tolist()):
            q_list = row_to_prefix.get(r_idx, [])
            off = row_offsets[r_idx]
            uid = rows[r_idx]["uid"]
            for qidx, _kc, pos in q_list:
                slot = off + (qidx - 1)
                pred_sum[slot] += float(preds_np[b_i, pos])
                pred_cnt[slot] += 1
                if is_moe:
                    moe_positions.append((b_i, pos, uid))
        if is_moe:
            _accumulate_moe(model.get_moe_diagnostics(), moe_positions)

    # Pass 2: Batched single-target sliding windows (secondary KCs & positions >= window_len)
    if single_targets:
        win_ds = _SingleTargetWindowDataset(rows, single_targets, window_len=window_len)
        win_loader = DataLoader(win_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        for q_b, c_b, r_b, t_pos_b, idx_b in win_loader:
            q_d = q_b.to(device, non_blocking=True)
            c_d = c_b.to(device, non_blocking=True)
            r_d = r_b.to(device, non_blocking=True)
            t_pos_d = t_pos_b.to(device, non_blocking=True)
            preds, _ = model(c_d, r_d, q_d)
            scores = preds.gather(1, t_pos_d.unsqueeze(1)).squeeze(1).float().cpu().numpy()

            moe_positions = []
            t_pos_list = t_pos_b.tolist()
            for b_i, t_idx in enumerate(idx_b.tolist()):
                r_idx, qidx, _kc = single_targets[t_idx]
                slot = row_offsets[r_idx] + (qidx - 1)
                pred_sum[slot] += float(scores[b_i])
                pred_cnt[slot] += 1
                if is_moe:
                    moe_positions.append((b_i, t_pos_list[b_i], rows[r_idx]["uid"]))
            if is_moe:
                _accumulate_moe(model.get_moe_diagnostics(), moe_positions)

    if (pred_cnt <= 0).any():
        raise RuntimeError("Incomplete strict question coverage during evaluation")

    late_mean = pred_sum / pred_cnt
    if not np.isfinite(late_mean).all():
        raise ValueError("Non-finite predictions encountered during strict evaluation")

    frame = pd.DataFrame(
        {
            "orirow": uids_arr,
            "qidx": qidx_arr,
            "late_trues": label_arr,
            "late_mean": late_mean,
        }
    )

    moe_diag: Dict[str, Any] = {}
    if is_moe:
        if ffn_w_sum_per_layer is not None and ffn_tok_cnt > 0:
            n_exp = len(ffn_w_sum_per_layer[0])
            moe_diag["ffn_expert_loads_per_layer"] = [
                (w / ffn_tok_cnt).tolist() for w in ffn_w_sum_per_layer
            ]
            moe_diag["ffn_norm_entropy_per_layer"] = [
                float(e / ffn_tok_cnt / math.log(n_exp)) for e in ffn_ent_sum_per_layer
            ]
            moe_diag["stu_ffn_weights"] = {
                uid: (stu_ffn_sum[uid] / stu_ffn_cnt[uid]).tolist() for uid in stu_ffn_sum
            }
        if head_w_sum is not None and head_tok_cnt > 0:
            n_h = len(head_w_sum)
            moe_diag["head_expert_loads"] = (head_w_sum / head_tok_cnt).tolist()
            moe_diag["head_norm_entropy"] = float(head_ent_sum / head_tok_cnt / math.log(n_h))
            moe_diag["stu_head_weights"] = {
                uid: (stu_head_sum[uid] / stu_head_cnt[uid]).tolist() for uid in stu_head_sum
            }
        if decay_w_sum is not None and decay_tok_cnt > 0:
            moe_diag["decay_expert_loads"] = (decay_w_sum / decay_tok_cnt).tolist()

    if was_training:
        model.train()
    return frame, moe_diag


def summarize_strict_frame(
    frame: pd.DataFrame,
    moe_diag: Optional[Dict[str, Any]] = None,
    min_targets: int = 20,
    min_minority: int = 5,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute exact float64 and pyKT round4 metrics + regime-stratified MoE stats."""
    uids = frame["orirow"].to_numpy(dtype=np.int64)
    trues = frame["late_trues"].to_numpy(dtype=np.int64)
    preds_raw = frame["late_mean"].to_numpy(dtype=np.float64)
    preds_r4 = round4_pykt(preds_raw)

    pooled_raw = float(roc_auc_score(trues, preds_raw))
    pooled_r4 = float(roc_auc_score(trues, preds_r4))
    bce = float(log_loss(trues, np.clip(preds_raw, 1e-7, 1.0 - 1e-7)))
    brier = float(np.mean((preds_raw - trues) ** 2))
    z_std = float(safe_logit(preds_raw).std())

    def _per_stu(p_vec: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame({"uid": uids, "y": trues, "p": p_vec})
        out = []
        for uid, g in df.groupby("uid", sort=True):
            y = g["y"].to_numpy(dtype=np.int64)
            p = g["p"].to_numpy(dtype=np.float64)
            n = len(y)
            pos = int(y.sum())
            minority = min(pos, n - pos)
            two_class = minority >= 1
            auc = float(roc_auc_score(y, p)) if two_class else np.nan
            sw = float(np.mean(y[1:] != y[:-1])) if n > 1 else np.nan
            out.append(
                {
                    "uid": int(uid),
                    "n": n,
                    "pos": pos,
                    "r_mean": float(pos / n),
                    "sw": sw,
                    "minority": minority,
                    "two_class": two_class,
                    "primary": bool(n >= min_targets and minority >= min_minority),
                    "strict_50_10": bool(n >= 50 and minority >= 10),
                    "auc": auc,
                }
            )
        return pd.DataFrame(out).set_index("uid")

    seq_raw = _per_stu(preds_raw)
    seq_r4 = _per_stu(preds_r4)

    def _agg(seq_df: pd.DataFrame, col: str) -> Dict[str, Any]:
        sub = seq_df[seq_df[col]].sort_index()
        v = sub["auc"].to_numpy(dtype=np.float64)
        n = len(v)
        if n == 0:
            return {"N": 0}
        s = np.sort(v)
        t10 = max(1, int(math.ceil(n * 0.10)))
        t20 = max(1, int(math.ceil(n * 0.20)))
        t25 = max(1, int(math.ceil(n * 0.25)))
        return {
            "N": int(n),
            "macro_auc": float(v.mean()),
            "std_ddof0": float(v.std(ddof=0)),
            "range": float(np.ptp(v)),
            "min_auc": float(s[0]),
            "max_auc": float(s[-1]),
            "min_uid": int(sub.index[int(np.argmin(v))]),
            "max_uid": int(sub.index[int(np.argmax(v))]),
            "range_without_min_and_max": float(s[-2] - s[1]) if n >= 4 else float(np.ptp(v)),
            "q05": float(np.quantile(v, 0.05)),
            "q50": float(np.quantile(v, 0.50)),
            "q95": float(np.quantile(v, 0.95)),
            "q95_minus_q05": float(np.quantile(v, 0.95) - np.quantile(v, 0.05)),
            "bottom10_mean": float(s[:t10].mean()),
            "bottom20_mean": float(s[:t20].mean()),
            "top25_mean": float(s[-t25:].mean()),
        }

    summary: Dict[str, Any] = {
        "events": int(len(trues)),
        "total_students": int(len(seq_raw)),
        "pooled_auc_raw": pooled_raw,
        "windowauclate_mean_r4": pooled_r4,
        "bce": bce,
        "brier": brier,
        "z_std": z_std,
        "primary_raw": _agg(seq_raw, "primary"),
        "primary_r4": _agg(seq_r4, "primary"),
        "all_two_class_raw": _agg(seq_raw, "two_class"),
        "strict_50_10_raw": _agg(seq_raw, "strict_50_10"),
    }

    # Summarize MoE routing specialization across student regimes
    if moe_diag:
        compact_moe: Dict[str, Any] = {}
        for k in (
            "ffn_expert_loads_per_layer",
            "ffn_norm_entropy_per_layer",
            "head_expert_loads",
            "head_norm_entropy",
            "decay_expert_loads",
        ):
            if k in moe_diag:
                compact_moe[k] = moe_diag[k]

        prim = seq_raw[seq_raw["primary"]].sort_index()
        if len(prim) >= 10:
            q10 = prim["auc"].quantile(0.10)
            q90 = prim["auc"].quantile(0.90)
            acc_q25 = prim["r_mean"].quantile(0.25)
            acc_q75 = prim["r_mean"].quantile(0.75)
            groups = {
                "auc_bot10": prim[prim["auc"] <= q10].index.tolist(),
                "auc_mid80": prim[(prim["auc"] > q10) & (prim["auc"] < q90)].index.tolist(),
                "auc_top10": prim[prim["auc"] >= q90].index.tolist(),
                "acc_low25": prim[prim["r_mean"] <= acc_q25].index.tolist(),
                "acc_high25": prim[prim["r_mean"] >= acc_q75].index.tolist(),
            }
            for wkey, outkey in [
                ("stu_ffn_weights", "ffn_routing_by_regime"),
                ("stu_head_weights", "head_routing_by_regime"),
            ]:
                if wkey in moe_diag:
                    mapping = moe_diag[wkey]
                    compact_moe[outkey] = {
                        gname: np.mean([mapping[u] for u in uids_g if u in mapping], axis=0).tolist()
                        for gname, uids_g in groups.items()
                        if any(u in mapping for u in uids_g)
                    }
        summary["moe_diagnostics"] = compact_moe

    return summary, seq_raw, seq_r4


def compare_against_baseline(
    base_summary: Dict[str, Any],
    base_seq: pd.DataFrame,
    cand_summary: Dict[str, Any],
    cand_seq: pd.DataFrame,
    use_round4: bool = False,
    bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired student-level comparison with variance decomposition & bootstrap 95% CI."""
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
    key_pool = "windowauclate_mean_r4" if use_round4 else "pooled_auc_raw"
    bm, cm = base_summary[key_p], cand_summary[key_p]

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

    pooled_delta = float(cand_summary[key_pool] - base_summary[key_pool])
    macro_delta = float(cm["macro_auc"] - bm["macro_auc"])
    std_delta = float(cm["std_ddof0"] - bm["std_ddof0"])
    range_delta = float(cm["range"] - bm["range"])

    checks = {
        "pooled_improved": pooled_delta > 0,
        "macro_improved": macro_delta > 0,
        "std_reduced": std_delta < 0,
        "range_reduced": range_delta < 0,
        "fixed_bottom10_preserved": float(d[w10].mean()) >= 0,
        "own_bottom10_preserved": float(cm["bottom10_mean"] - bm["bottom10_mean"]) >= 0,
        "fixed_top25_preserved": float(d[s25].mean()) >= 0,
    }

    return {
        "N": int(n),
        "pooled_delta": pooled_delta,
        "bce_delta": float(cand_summary["bce"] - base_summary["bce"]),
        "macro_delta": macro_delta,
        "std_delta": std_delta,
        "std_pct_reduction": float(-std_delta / bm["std_ddof0"] * 100.0),
        "range_delta": range_delta,
        "range_pct_reduction": float(-range_delta / bm["range"] * 100.0),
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
        "decline_gt_001": int((d < -0.01).sum()),
        "worst_delta": float(d.min()),
        "best_delta": float(d.max()),
        "two_cov_base_delta": 2.0 * cov_ad,
        "var_delta": var_d,
        "var_diff_check": var_diff,
        "bootstrap_ci95": ci,
        "checks": checks,
        "all_four_targets_pass": bool(
            pooled_delta > 0 and macro_delta > 0 and std_delta < 0 and range_delta < 0
        ),
        "full_fairness_pass": all(checks.values()),
    }
