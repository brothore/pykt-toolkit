"""Fast, strictly leak-free data loading for question-level KT datasets (NIPS34, Peiyou, ASSIST2009)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DATA_ROOT = Path("/root/pykt-toolkit/data")
DATA_CONFIG_PATH = Path("/root/pykt-toolkit/configs/data_config.json")


def load_dataset_config(dataset_name: str) -> Dict[str, Any]:
    cfg = json.loads(DATA_CONFIG_PATH.read_text())[dataset_name]
    cfg = dict(cfg)
    cfg["dpath"] = str(DATA_ROOT / dataset_name)
    return cfg


def parse_quelevel_csv(
    csv_path: Path,
    max_concepts: int,
    folds: Optional[set] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Parse train_valid_quelevel.csv or test_quelevel.csv into compact numpy records."""
    df = pd.read_csv(csv_path)
    if folds is not None and "fold" in df.columns:
        df = df[df["fold"].isin(folds)].copy()
    has_timestamps = "timestamps" in df.columns
    records: List[Dict[str, Any]] = []
    for row in df.itertuples(index=False):
        q = np.fromstring(str(row.questions), sep=",", dtype=np.int64)
        r = np.fromstring(str(row.responses), sep=",", dtype=np.int64)
        raw_c = str(row.concepts).split(",")
        L = len(q)
        if L < 3 or len(r) != L or len(raw_c) != L:
            raise ValueError(f"Malformed sequence uid={row.uid}")
        c = np.full((L, max_concepts), -1, dtype=np.int64)
        for i, cs in enumerate(raw_c):
            if cs != "-1":
                vals = [int(x) for x in cs.split("_")]
                c[i, : len(vals)] = vals
        if has_timestamps:
            t = np.fromstring(str(row.timestamps), sep=",", dtype=np.int64)
            if len(t) != L:
                raise ValueError(f"Timestamp length mismatch uid={row.uid}")
        else:
            t = np.zeros(L, dtype=np.int64)
        records.append(
            {
                "uid": int(row.uid),
                "fold": int(row.fold) if hasattr(row, "fold") else -1,
                "oof_idx": -1,
                "q": q,
                "c": c,
                "r": r,
                "t": t,
                "length": L,
            }
        )
    return records, has_timestamps


def _slice_pad_record(
    rec: Dict[str, Any],
    start: int,
    stop: int,
    max_len: int,
    max_concepts: int,
    score_from: int = 1,
) -> Dict[str, torch.Tensor]:
    """Slice rec[start:stop] and pad to max_len; targets are positions >= score_from inside slice."""
    size = stop - start
    q = np.zeros(max_len, dtype=np.int64)
    c = np.full((max_len, max_concepts), -1, dtype=np.int64)
    r = np.zeros(max_len, dtype=np.int64)
    t = np.zeros(max_len, dtype=np.int64)
    valid = np.zeros(max_len, dtype=np.bool_)
    smask = np.zeros(max_len - 1, dtype=np.bool_)

    q[:size] = rec["q"][start:stop]
    c[:size] = rec["c"][start:stop]
    r[:size] = rec["r"][start:stop]
    t[:size] = rec["t"][start:stop]
    valid[:size] = True
    # Shifted targets correspond to indices 1..size-1 of the slice (positions 0..size-2 in smask)
    if size > 1:
        lo = max(1, score_from)
        smask[lo - 1 : size - 1] = True

    out = {
        "uid": torch.tensor(rec["uid"], dtype=torch.long),
        "oof_idx": torch.tensor(int(rec.get("oof_idx", -1)), dtype=torch.long),
        "q": torch.from_numpy(q),
        "c": torch.from_numpy(c),
        "r": torch.from_numpy(r),
        "t": torch.from_numpy(t),
        "valid": torch.from_numpy(valid),
        "smask": torch.from_numpy(smask),
        "length": torch.tensor(size, dtype=torch.long),
    }
    if "teacher_z" in rec and rec["teacher_z"] is not None:
        tz = np.zeros(max_len - 1, dtype=np.float32)
        km = np.zeros(max_len - 1, dtype=np.bool_)
        if size > 1:
            # teacher_z has length L-1 indexed by absolute target (qidx - 1) in [0..L-2]
            tz[: size - 1] = rec["teacher_z"][start : stop - 1]
            km[: size - 1] = smask[: size - 1] & np.isfinite(tz[: size - 1])
            tz = np.where(np.isfinite(tz), tz, 0.0)
        out["teacher_z"] = torch.from_numpy(tz)
        out["kd_mask"] = torch.from_numpy(km)
    return out


class TrainSequenceDataset(Dataset):
    """Training dataset supporting pyKT fixed 200-chunks, random-offset sliding windows, or long sequences."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        max_concepts: int,
        seq_len: int = 200,
        mode: str = "random_window",
        overlap_stride: int = 100,
        seed: int = 42,
    ):
        self.records = records
        self.max_concepts = max_concepts
        self.seq_len = seq_len
        self.mode = mode
        self.overlap_stride = overlap_stride
        self.rng = np.random.default_rng(seed)
        self.items: List[Tuple[int, int, int]] = []  # (rec_idx, start, stop)

        if mode == "pykt_fixed":
            for idx, rec in enumerate(records):
                L = rec["length"]
                for start in range(0, L, seq_len):
                    stop = min(L, start + seq_len)
                    if stop - start >= 2:
                        self.items.append((idx, start, stop))
        elif mode == "overlap_fixed":
            for idx, rec in enumerate(records):
                L = rec["length"]
                if L <= seq_len:
                    self.items.append((idx, 0, L))
                else:
                    starts = list(range(0, L - seq_len + 1, overlap_stride))
                    if starts[-1] != L - seq_len:
                        starts.append(L - seq_len)
                    for st in starts:
                        self.items.append((idx, st, st + seq_len))
        elif mode == "random_window":
            # Same number of chunks per student as pykt_fixed, but randomized offsets every epoch!
            for idx, rec in enumerate(records):
                L = rec["length"]
                n_chunks = max(1, (L + seq_len - 1) // seq_len)
                for k in range(n_chunks):
                    self.items.append((idx, k, n_chunks))
        elif mode == "full":
            for idx, rec in enumerate(records):
                self.items.append((idx, 0, min(rec["length"], seq_len)))
        else:
            raise ValueError(f"Unknown train mode: {mode}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self.mode == "random_window":
            rec_idx, k, n_chunks = self.items[index]
            rec = self.records[rec_idx]
            L = rec["length"]
            if L <= self.seq_len:
                start, stop = 0, L
            elif k == 0:
                # Always include a clean prefix window [0, seq_len] so early positions are well-calibrated
                start, stop = 0, self.seq_len
            else:
                # Sample random window covering the rest of the sequence (matching test sliding windows!)
                max_start = L - self.seq_len
                # Stratified span so every part of long sequences is covered
                lo = max(1, int((k - 1) * max_start / max(1, n_chunks - 1)))
                hi = min(max_start, int(k * max_start / max(1, n_chunks - 1)))
                start = int(self.rng.integers(lo, hi + 1)) if hi >= lo else int(self.rng.integers(0, max_start + 1))
                stop = start + self.seq_len
            return _slice_pad_record(rec, start, stop, self.seq_len, self.max_concepts, score_from=1)
        else:
            rec_idx, start, stop = self.items[index]
            rec = self.records[rec_idx]
            return _slice_pad_record(rec, start, stop, self.seq_len, self.max_concepts, score_from=1)


class CanonicalWindowEvalDataset(Dataset):
    """Exact pyKT 200-step causal sliding-window dataset (100% identical targets to evaluate_window.py)."""

    def __init__(self, records: List[Dict[str, Any]], max_concepts: int, window_len: int = 200):
        self.records = records
        self.max_concepts = max_concepts
        self.window_len = window_len
        self.windows: List[Tuple[int, int, bool]] = []  # (rec_idx, stop, is_first)
        for idx, rec in enumerate(records):
            L = rec["length"]
            first = min(L, window_len)
            self.windows.append((idx, first, True))
            for stop in range(window_len + 1, L + 1):
                self.windows.append((idx, stop, False))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rec_idx, stop, is_first = self.windows[index]
        rec = self.records[rec_idx]
        start = max(0, stop - self.window_len)
        size = stop - start
        score_from = 1 if is_first else (size - 1)
        item = _slice_pad_record(rec, start, stop, self.window_len, self.max_concepts, score_from=score_from)
        # Also return absolute target qidx (1..L-1) for strict alignment checks
        qidx = np.full(self.window_len - 1, -1, dtype=np.int64)
        if size > 1:
            qidx[: size - 1] = np.arange(start + 1, stop, dtype=np.int64)
        item["qidx"] = torch.from_numpy(qidx)
        return item


class FullSequenceEvalDataset(Dataset):
    """Evaluates each full student sequence in one causal pass (no 200-step amnesia)."""

    def __init__(self, records: List[Dict[str, Any]], max_concepts: int):
        self.records = records
        self.max_concepts = max_concepts
        self.max_len = max(r["length"] for r in records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rec = self.records[index]
        return {
            "uid": rec["uid"],
            "oof_idx": int(rec.get("oof_idx", -1)),
            "q": rec["q"],
            "c": rec["c"],
            "r": rec["r"],
            "t": rec["t"],
            "length": rec["length"],
        }


def collate_full_sequences(batch: List[Dict[str, Any]], max_concepts: int) -> Dict[str, torch.Tensor]:
    """Dynamic-length padding collate for fast full-sequence training/eval."""
    B = len(batch)
    max_len = max(item["length"] for item in batch)
    q = np.zeros((B, max_len), dtype=np.int64)
    c = np.full((B, max_len, max_concepts), -1, dtype=np.int64)
    r = np.zeros((B, max_len), dtype=np.int64)
    t = np.zeros((B, max_len), dtype=np.int64)
    valid = np.zeros((B, max_len), dtype=np.bool_)
    smask = np.zeros((B, max_len - 1), dtype=np.bool_)
    qidx = np.full((B, max_len - 1), -1, dtype=np.int64)
    uids = np.zeros(B, dtype=np.int64)
    oof_idxs = np.full(B, -1, dtype=np.int64)
    lengths = np.zeros(B, dtype=np.int64)

    for i, item in enumerate(batch):
        L = item["length"]
        uids[i] = item["uid"]
        oof_idxs[i] = int(item.get("oof_idx", -1))
        lengths[i] = L
        q[i, :L] = item["q"]
        c[i, :L] = item["c"]
        r[i, :L] = item["r"]
        t[i, :L] = item["t"]
        valid[i, :L] = True
        if L > 1:
            smask[i, : L - 1] = True
            qidx[i, : L - 1] = np.arange(1, L, dtype=np.int64)

    return {
        "uid": torch.from_numpy(uids),
        "oof_idx": torch.from_numpy(oof_idxs),
        "q": torch.from_numpy(q),
        "c": torch.from_numpy(c),
        "r": torch.from_numpy(r),
        "t": torch.from_numpy(t),
        "valid": torch.from_numpy(valid),
        "smask": torch.from_numpy(smask),
        "qidx": torch.from_numpy(qidx),
        "length": torch.from_numpy(lengths),
    }


def compute_train_item_priors(
    train_records: List[Dict[str, Any]],
    num_q: int,
    num_c: int,
    prior_strength_q: float = 10.0,
    prior_strength_c: float = 10.0,
) -> Dict[str, Any]:
    """Strictly train-fold-only Bayesian smoothed item & concept prior accuracy and counts."""
    q_cnt = np.zeros(num_q, dtype=np.float64)
    q_cor = np.zeros(num_q, dtype=np.float64)
    c_cnt = np.zeros(num_c, dtype=np.float64)
    c_cor = np.zeros(num_c, dtype=np.float64)
    total_cnt = 0.0
    total_cor = 0.0

    for rec in train_records:
        q = rec["q"]
        c = rec["c"]
        r = rec["r"]
        total_cnt += len(r)
        total_cor += float(r.sum())
        np.add.at(q_cnt, q, 1.0)
        np.add.at(q_cor, q, r)
        valid_c = c >= 0
        if valid_c.any():
            c_vals = c[valid_c]
            r_rep = np.broadcast_to(r[:, None], c.shape)[valid_c]
            np.add.at(c_cnt, c_vals, 1.0)
            np.add.at(c_cor, c_vals, r_rep)

    global_rate = float(total_cor / max(1.0, total_cnt))
    c_rate = (c_cor + prior_strength_c * global_rate) / (c_cnt + prior_strength_c)
    q_rate = (q_cor + prior_strength_q * global_rate) / (q_cnt + prior_strength_q)
    q_logit = np.log(np.clip(q_rate, 1e-4, 1 - 1e-4) / np.clip(1.0 - q_rate, 1e-4, 1 - 1e-4))
    c_logit = np.log(np.clip(c_rate, 1e-4, 1 - 1e-4) / np.clip(1.0 - c_rate, 1e-4, 1 - 1e-4))

    return {
        "global_rate": global_rate,
        "q_rate": q_rate.astype(np.float32),
        "q_logit": q_logit.astype(np.float32),
        "q_log_cnt": np.log1p(q_cnt).astype(np.float32),
        "c_rate": c_rate.astype(np.float32),
        "c_logit": c_logit.astype(np.float32),
    }


def compute_train_svd_and_graph(
    train_records: List[Dict[str, Any]],
    num_q: int,
    num_c: int,
    q_rate: np.ndarray,
    global_rate: float,
    svd_dim: int = 32,
) -> Dict[str, np.ndarray]:
    """Compute strictly train-fold-only SVD item latent factors and static Q-C bipartite graph.

    1) SVD item factors: Truncated SVD on centered train student-question residual matrix
       R_{u,q} = r_{u,q} - q_rate[q] - (mean(r_u) - global_rate). Zero val/test leakage.
    2) Q-C incidence edges: normalized question-to-concept mapping from training sequences
       (plus all sequences' static Q->C mapping if passed separately? No: even better, compute
       from train_records ONLY so zero val/test info ever touches any buffer, and unseen items
       gracefully fall back to self-loop!).
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import svds

    rows_i, cols_j, vals = [], [], []
    # Also collect static Q->C adjacency from train_records
    qc_rows, qc_cols = [], []
    seen_qc = set()

    for idx, rec in enumerate(train_records):
        qs = rec["q"]
        cs = rec["c"]
        rs = rec["r"].astype(np.float64)
        s_mean = float(rs.mean())
        res = rs - q_rate[qs] - (s_mean - global_rate)
        rows_i.append(np.full(len(qs), idx, dtype=np.int32))
        cols_j.append(qs.astype(np.int32))
        vals.append(res)

        # Unique Q-C pairs in this student
        for qi, ci_row in zip(qs, cs):
            qi_int = int(qi)
            for c_val in ci_row:
                ci_int = int(c_val)
                if ci_int >= 0:
                    pair = (qi_int, ci_int)
                    if pair not in seen_qc:
                        seen_qc.add(pair)
                        qc_rows.append(qi_int)
                        qc_cols.append(ci_int)

    R = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_j))),
        shape=(len(train_records), num_q),
        dtype=np.float64,
    )
    k = min(svd_dim, min(R.shape) - 2)
    if k >= 2:
        _, S, Vt = svds(R, k=k)
        order = np.argsort(S)[::-1]
        S = S[order]
        Vt = Vt[order]
        # Scale by sqrt(S) so top latent cognitive factors carry larger magnitude
        V_q = (Vt.T * np.sqrt(np.maximum(S, 1e-8))).astype(np.float32)  # [Q, k]
        # L2 normalize for stable cosine similarity (unseen items stay 0 vector)
        norms = np.linalg.norm(V_q, axis=1, keepdims=True)
        V_q_norm = np.where(norms > 1e-6, V_q / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
        if k < svd_dim:
            pad = np.zeros((num_q, svd_dim - k), dtype=np.float32)
            V_q_norm = np.concatenate([V_q_norm, pad], axis=1)
    else:
        V_q_norm = np.zeros((num_q, svd_dim), dtype=np.float32)

    return {
        "svd_item_vec": V_q_norm,  # [Q, svd_dim], unit-norm for seen items, 0 for unseen
        "qc_rows": np.asarray(qc_rows, dtype=np.int64),
        "qc_cols": np.asarray(qc_cols, dtype=np.int64),
    }


def compute_train_oof_priors_and_svd(
    train_records: List[Dict[str, Any]],
    num_q: int,
    num_c: int,
    svd_dim: int = 32,
) -> Dict[str, Any]:
    """Compute full train-fold priors/SVD plus strictly Out-Of-Fold (OOF) sub-fold priors & Procrustes-aligned SVD.

    Eliminates in-sample SVD/prior target memorization during training: for every training student
    in internal sub-fold f, both item_prior_logit[f] and svd_item_vec[f] are computed EXCLUSIVELY
    from the OTHER training sub-folds (zero access to student u's own responses), then orthogonally
    Procrustes-aligned to the full train-fold SVD basis (preserving 100% of pairwise cosine similarities).
    """
    from scipy.linalg import orthogonal_procrustes

    full_priors = compute_train_item_priors(train_records, num_q, num_c)
    full_struct = compute_train_svd_and_graph(
        train_records, num_q, num_c, full_priors["q_rate"], full_priors["global_rate"], svd_dim=svd_dim
    )
    V_full = full_struct["svd_item_vec"].astype(np.float64)

    sub_folds = sorted({int(r.get("fold", -1)) for r in train_records})
    if len(sub_folds) < 2:
        # Fallback: assign synthetic 4 deterministic sub-folds by uid hash
        for r in train_records:
            r["oof_idx"] = int(r["uid"]) % 4
        sub_folds = [0, 1, 2, 3]
        key_name = "oof_idx"
    else:
        sf_map = {sf: idx for idx, sf in enumerate(sub_folds)}
        for r in train_records:
            r["oof_idx"] = sf_map[int(r["fold"])]
        sub_folds = list(range(len(sub_folds)))
        key_name = "oof_idx"

    K_sf = len(sub_folds)
    oof_q_logit = np.zeros((K_sf, num_q), dtype=np.float32)
    oof_svd = np.zeros((K_sf, num_q, svd_dim), dtype=np.float32)

    for sf_idx in sub_folds:
        other_recs = [r for r in train_records if r[key_name] != sf_idx]
        p_sf = compute_train_item_priors(other_recs, num_q, num_c)
        s_sf = compute_train_svd_and_graph(
            other_recs, num_q, num_c, p_sf["q_rate"], p_sf["global_rate"], svd_dim=svd_dim
        )
        oof_q_logit[sf_idx] = p_sf["q_logit"]
        V_sf = s_sf["svd_item_vec"].astype(np.float64)
        # Orthogonal Procrustes alignment on jointly-seen items (100% preserves pairwise cosines!)
        seen_both = (np.linalg.norm(V_sf, axis=1) > 1e-5) & (np.linalg.norm(V_full, axis=1) > 1e-5)
        if seen_both.sum() >= svd_dim:
            R_mat, _ = orthogonal_procrustes(V_sf[seen_both], V_full[seen_both])
            V_aligned = V_sf @ R_mat
            norms = np.linalg.norm(V_aligned, axis=1, keepdims=True)
            V_aligned = np.where(norms > 1e-6, V_aligned / np.maximum(norms, 1e-6), 0.0)
            oof_svd[sf_idx] = V_aligned.astype(np.float32)
        else:
            oof_svd[sf_idx] = V_sf.astype(np.float32)

    return {
        "priors": full_priors,
        "struct": full_struct,
        "oof_q_logit": oof_q_logit,
        "oof_svd_item_vec": oof_svd,
    }

