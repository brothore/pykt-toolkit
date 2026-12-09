"""Fast, reproducible training & dual-protocol evaluation runner for EquiKT v2 (with EMA + SWA + SVD/Graph)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from pykt.models.equikt import EquiKT, EquiKTConfig, compute_equikt_loss
from pykt.models.equikt_v3 import build_equikt_model, compute_any_equikt_loss
from scripts.equikt.data import (
    load_dataset_config,
    parse_quelevel_csv,
    TrainSequenceDataset,
    CanonicalWindowEvalDataset,
    FullSequenceEvalDataset,
    collate_full_sequences,
    compute_train_item_priors,
    compute_train_svd_and_graph,
    compute_train_oof_priors_and_svd,
)
from scripts.equikt.metrics import summarize_predictions, fast_val_metrics, format_metrics_line


def set_deterministic_seed(seed: int) -> None:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_full_sequences(
    model: EquiKT,
    records: List[Dict[str, Any]],
    max_concepts: int,
    device: str = "cuda",
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast single-pass causal evaluation over full student sequences (scores 1..L-1 once each)."""
    model.eval()
    ds = FullSequenceEvalDataset(records, max_concepts)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_full_sequences(b, max_concepts),
    )
    all_u, all_qidx, all_y, all_p = [], [], [], []
    use_amp = device == "cuda"
    for batch in loader:
        q = batch["q"].to(device, non_blocking=True)
        c = batch["c"].to(device, non_blocking=True)
        r = batch["r"].to(device, non_blocking=True)
        t = batch["t"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            outs = model(q, c, r, t, valid)
        probs = outs["probs"].float().cpu().numpy()
        sm = batch["smask"].numpy()
        y_shft = batch["r"][:, 1:].numpy()
        qidx = batch["qidx"].numpy()
        uids = batch["uid"].numpy()
        for b in range(len(uids)):
            m = sm[b]
            n = int(m.sum())
            if n == 0:
                continue
            all_u.append(np.full(n, uids[b], dtype=np.int64))
            all_qidx.append(qidx[b][m])
            all_y.append(y_shft[b][m])
            all_p.append(probs[b][m])
    return (
        np.concatenate(all_u),
        np.concatenate(all_qidx),
        np.concatenate(all_y),
        np.concatenate(all_p),
    )


@torch.no_grad()
def evaluate_full_sequences_with_towers(
    model: nn.Module,
    records: List[Dict[str, Any]],
    max_concepts: int,
    device: str = "cuda",
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Single-pass full-sequence eval returning fused probs AND per-tower probs for decoupled multi-tower models."""
    model.eval()
    ds = FullSequenceEvalDataset(records, max_concepts)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_full_sequences(b, max_concepts),
    )
    all_u, all_qidx, all_y, all_p = [], [], [], []
    tower_buf: Dict[str, List[np.ndarray]] = {}
    use_amp = device == "cuda"
    for batch in loader:
        q = batch["q"].to(device, non_blocking=True)
        c = batch["c"].to(device, non_blocking=True)
        r = batch["r"].to(device, non_blocking=True)
        t = batch["t"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            outs = model(q, c, r, t, valid)
        probs = outs["probs"].float().cpu().numpy()
        sm = batch["smask"].numpy()
        y_shft = batch["r"][:, 1:].numpy()
        qidx = batch["qidx"].numpy()
        uids = batch["uid"].numpy()
        b_idx, t_idx = np.where(sm)
        if len(b_idx) == 0:
            continue
        all_u.append(uids[b_idx])
        all_qidx.append(qidx[b_idx, t_idx])
        all_y.append(y_shft[b_idx, t_idx])
        all_p.append(probs[b_idx, t_idx])
        for tk in ("tower1", "tower2", "tower3", "tower4", "tower5"):
            if tk in outs:
                tp = outs[tk]["probs"].float().cpu().numpy()
                tower_buf.setdefault(tk, []).append(tp[b_idx, t_idx])
    tower_probs = {tk: np.concatenate(arr) for tk, arr in tower_buf.items()}
    return (
        np.concatenate(all_u),
        np.concatenate(all_qidx),
        np.concatenate(all_y),
        np.concatenate(all_p),
        tower_probs,
    )


def fit_dev_simplex_weights(
    tower_probs: Dict[str, np.ndarray],
    y: np.ndarray,
    prior_w: Optional[np.ndarray] = None,
    min_w: float = 0.05,
    l2_reg: float = 0.002,
) -> Tuple[List[str], np.ndarray]:
    """Strictly convex L2-regularized simplex fit (M-1 scalars) minimizing DEV BCE in logit space."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    keys = [k for k in ("tower1", "tower2", "tower3", "tower4", "tower5") if k in tower_probs]
    M = len(keys)
    Z = np.stack([logit(np.clip(tower_probs[k].astype(np.float64), 1e-6, 1.0 - 1e-6)) for k in keys], axis=1)
    yf = y.astype(np.float64)
    w0 = np.full(M, 1.0 / M, dtype=np.float64) if prior_w is None else np.asarray(prior_w, dtype=np.float64)
    w0 = w0 / w0.sum()

    def obj_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = Z @ w
        p = expit(z)
        # Numerically stable BCE: mean(log(1 + exp(z)) - y*z)
        bce = np.mean(np.logaddexp(0.0, z) - yf * z)
        reg = 0.5 * l2_reg * np.sum((w - w0) ** 2)
        grad = (Z.T @ (p - yf)) / float(len(yf)) + l2_reg * (w - w0)
        return float(bce + reg), grad

    bounds = [(min_w, 1.0 - min_w * (M - 1)) for _ in range(M)]
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(M)}
    res = minimize(obj_and_grad, w0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-9})
    w_opt = np.clip(res.x, min_w, 1.0)
    w_opt = w_opt / w_opt.sum()
    return keys, w_opt


@torch.no_grad()
def evaluate_canonical_windows(
    model: EquiKT,
    records: List[Dict[str, Any]],
    max_concepts: int,
    window_len: int = 200,
    device: str = "cuda",
    batch_size: int = 256,
    num_workers: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pyKT native 200-step causal sliding-window evaluation (100% canonical windowauclate_mean)."""
    model.eval()
    ds = CanonicalWindowEvalDataset(records, max_concepts, window_len=window_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    all_u, all_qidx, all_y, all_p = [], [], [], []
    use_amp = device == "cuda"
    for batch in loader:
        q = batch["q"].to(device, non_blocking=True)
        c = batch["c"].to(device, non_blocking=True)
        r = batch["r"].to(device, non_blocking=True)
        t = batch["t"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            outs = model(q, c, r, t, valid)
        probs = outs["probs"].float().cpu().numpy()
        sm = batch["smask"].numpy()
        y_shft = batch["r"][:, 1:].numpy()
        qidx = batch["qidx"].numpy()
        uids = batch["uid"].numpy()
        b_idx, t_idx = np.where(sm)
        if len(b_idx) > 0:
            all_u.append(uids[b_idx])
            all_qidx.append(qidx[b_idx, t_idx])
            all_y.append(y_shft[b_idx, t_idx])
            all_p.append(probs[b_idx, t_idx])
    u = np.concatenate(all_u)
    qidx_arr = np.concatenate(all_qidx)
    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    order = np.lexsort((qidx_arr, u))
    return u[order], qidx_arr[order], y[order], p[order]


def average_state_dicts(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if len(states) == 1:
        return copy.deepcopy(states[0])
    avg = {}
    for k in states[0]:
        v0 = states[0][k]
        if v0.is_floating_point():
            avg[k] = (sum(s[k].float() for s in states) / float(len(states))).to(v0.dtype)
        else:
            avg[k] = v0.clone()
    return avg


class ModelEMA:
    """Exponential moving average of model weights for low-variance predictions."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict_like(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in model.state_dict().items():
            out[k] = self.shadow[k].to(dtype=v.dtype, device="cpu").clone()
        return out


def train_and_eval(
    dataset_name: str,
    fold: int,
    seed: int,
    cfg: EquiKTConfig,
    out_dir: Path,
    *,
    train_mode: str = "random_window",
    seq_len: int = 200,
    batch_size: int = 64,
    num_epochs: int = 40,
    patience: int = 10,
    lr: float = 4e-4,
    weight_decay: float = 2e-2,
    grad_clip: float = 1.0,
    swa_top_k: int = 3,
    ema_decay: float = 0.995,
    eval_protocol: str = "both",
    eval_test: bool = False,
    select_metric: str = "pooled",
    save_preds: bool = True,
    tower1_lr_mult: float = 1.5,
    mamba_lr_mult: float = 0.75,
    subfold_holdout: int = -1,
    kd_oof_path: str = "",
    per_tower_select: bool = False,
    fit_dev_simplex: bool = False,
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    set_deterministic_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    dcfg = load_dataset_config(dataset_name)
    dpath = Path(dcfg["dpath"])
    all_folds = set(dcfg["folds"])
    if subfold_holdout >= 0:
        assert subfold_holdout != fold and subfold_holdout in all_folds, (
            f"Invalid subfold_holdout={subfold_holdout} for fold={fold}, all_folds={all_folds}"
        )
        assert not eval_test, "subfold_holdout is strictly for train-fold OOF generation, never eval_test!"
        train_folds = all_folds - {fold, subfold_holdout}
        val_folds = {subfold_holdout}
    else:
        train_folds = all_folds - {fold}
        val_folds = {fold}

    train_recs, has_ts = parse_quelevel_csv(dpath / "train_valid_quelevel.csv", dcfg["max_concepts"], folds=train_folds)
    val_recs, _ = parse_quelevel_csv(dpath / "train_valid_quelevel.csv", dcfg["max_concepts"], folds=val_folds)

    if kd_oof_path and cfg.kd_alpha > 0.0:
        kd_npz = np.load(kd_oof_path)
        kd_u = kd_npz["uids"].astype(np.int64)
        kd_qidx = kd_npz["qidx"].astype(np.int64)
        if "logits" in kd_npz:
            kd_z = kd_npz["logits"].astype(np.float32)
        else:
            p_clip = np.clip(kd_npz["preds"].astype(np.float64), 1e-5, 1.0 - 1e-5)
            kd_z = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        val_uid_set = {int(r["uid"]) for r in val_recs}
        kd_uid_set = set(np.unique(kd_u).tolist())
        overlap = val_uid_set & kd_uid_set
        assert len(overlap) == 0, f"DATA LEAKAGE BLOCKED: {len(overlap)} val uids found in kd_oof_path!"
        # Map per-uid sorted qidx (1..L-1) -> teacher_z[0..L-2]
        order = np.lexsort((kd_qidx, kd_u))
        kd_u, kd_qidx, kd_z = kd_u[order], kd_qidx[order], kd_z[order]
        uniq_u, starts, counts = np.unique(kd_u, return_index=True, return_counts=True)
        tz_map = {}
        for uid_val, st, cnt in zip(uniq_u, starts, counts):
            tz_map[int(uid_val)] = (kd_qidx[st : st + cnt], kd_z[st : st + cnt])
        matched_students = 0
        for rec in train_recs:
            L = rec["length"]
            arr = np.full(L - 1, np.nan, dtype=np.float32)
            if rec["uid"] in tz_map:
                qi, zi = tz_map[rec["uid"]]
                valid_qi = (qi >= 1) & (qi < L)
                arr[qi[valid_qi] - 1] = zi[valid_qi]
                matched_students += 1
            rec["teacher_z"] = arr
        print(
            f"[OOF-KD] Loaded {kd_oof_path}: matched {matched_students}/{len(train_recs)} train students "
            f"(0 val overlap verified!)",
            flush=True,
        )

    cfg.num_q = int(dcfg["num_q"])
    cfg.num_c = int(dcfg["num_c"])
    cfg.max_concepts = int(dcfg["max_concepts"])
    cfg.has_timestamps = bool(has_ts)

    # Strictly train-fold-only empirical item priors, SVD MIRT factors, and static Q-C graph!
    if cfg.use_oof_priors:
        oof_pack = compute_train_oof_priors_and_svd(train_recs, cfg.num_q, cfg.num_c, svd_dim=cfg.svd_dim)
        priors = oof_pack["priors"]
        struct = oof_pack["struct"]
        oof_q_logit = oof_pack["oof_q_logit"]
        oof_svd = oof_pack["oof_svd_item_vec"]
    else:
        priors = compute_train_item_priors(train_recs, cfg.num_q, cfg.num_c)
        struct = compute_train_svd_and_graph(
            train_recs, cfg.num_q, cfg.num_c, priors["q_rate"], priors["global_rate"], svd_dim=cfg.svd_dim
        )
        oof_q_logit = None
        oof_svd = None
    cfg.global_prior_rate = priors["global_rate"]

    model = build_equikt_model(cfg).to(device)
    model.set_structural_priors(
        priors["q_logit"],
        priors["q_log_cnt"],
        svd_item_vec=struct["svd_item_vec"],
        qc_rows=struct["qc_rows"],
        qc_cols=struct["qc_cols"],
    )
    if cfg.use_oof_priors and oof_q_logit is not None and hasattr(model, "set_oof_priors"):
        model.set_oof_priors(oof_q_logit, oof_svd)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if train_mode == "full":
        train_ds = FullSequenceEvalDataset(train_recs, cfg.max_concepts)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_full_sequences(b, cfg.max_concepts),
            num_workers=2,
            pin_memory=(device == "cuda"),
        )
    else:
        train_ds = TrainSequenceDataset(
            train_recs,
            cfg.max_concepts,
            seq_len=seq_len,
            mode=train_mode,
            seed=seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(device == "cuda"),
        )

    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        return (
            p.ndim <= 1
            or "bias" in name
            or "norm" in name
            or "logit_" in name
            or "fusion_scale" in name
            or "fusion_bias" in name
            or "decay" in name
            or "boost" in name
        )

    if cfg.arch_mode in (
        "equikt_v3",
        "equikt_v3_p2",
        "equikt_v4",
        "equikt_v4_quad",
        "equikt_v5_penta",
        "equikt_v6_quad_slot",
        "equikt_v6_penta_slot",
    ):
        t1_dec, t1_nodec, mb_dec, mb_nodec, rest_dec, rest_nodec = [], [], [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            no_dec = _is_no_decay(name, p)
            is_mamba_tower = (name.startswith("tower3.") and cfg.tri_t3_mode == "mamba" and cfg.arch_mode == "equikt_v4") or (
                name.startswith("tower4.") and cfg.arch_mode in ("equikt_v4_quad", "equikt_v5_penta", "equikt_v6_penta_slot")
            )
            if name.startswith("tower1."):
                (t1_nodec if no_dec else t1_dec).append(p)
            elif is_mamba_tower:
                (mb_nodec if no_dec else mb_dec).append(p)
            else:
                (rest_nodec if no_dec else rest_dec).append(p)
        param_groups = [
            {"params": t1_dec, "weight_decay": weight_decay, "lr": lr * tower1_lr_mult},
            {"params": t1_nodec, "weight_decay": 0.0, "lr": lr * tower1_lr_mult},
            {"params": mb_dec, "weight_decay": weight_decay * 1.5, "lr": lr * mamba_lr_mult},
            {"params": mb_nodec, "weight_decay": 0.0, "lr": lr * mamba_lr_mult},
            {"params": rest_dec, "weight_decay": weight_decay, "lr": lr},
            {"params": rest_nodec, "weight_decay": 0.0, "lr": lr},
        ]
        optimizer = torch.optim.AdamW([g for g in param_groups if g["params"]], lr=lr)
    else:
        decay_params, no_decay_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if _is_no_decay(name, p):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )
    total_steps = num_epochs * len(train_loader)
    warmup_steps = max(1, min(len(train_loader) * 2, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    best_score = -1e9
    best_epoch = 0
    best_ema_score = -1e9
    best_ema_epoch = 0
    best_ema_state = None
    top_checkpoints: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []
    tower_names = [tk for tk in ("tower1", "tower2", "tower3", "tower4", "tower5") if getattr(model, tk, None) is not None]
    use_per_tower = bool(per_tower_select and len(tower_names) >= 2)
    tower_top_k: Dict[str, List[Tuple[float, int, Dict[str, torch.Tensor]]]] = {tk: [] for tk in tower_names}
    tower_best_raw: Dict[str, Tuple[float, int]] = {tk: (-1e9, 0) for tk in tower_names}
    tower_best_ema: Dict[str, Tuple[float, int, Optional[Dict[str, torch.Tensor]]]] = {
        tk: (-1e9, 0, None) for tk in tower_names
    }
    history = []
    use_amp = device == "cuda"

    for epoch in range(1, num_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sums = {"total": 0.0, "bce_pooled": 0.0, "rank": 0.0, "aux": 0.0}
        n_batches = 0
        for batch in train_loader:
            q = batch["q"].to(device, non_blocking=True)
            c = batch["c"].to(device, non_blocking=True)
            r = batch["r"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            smask = batch["smask"].to(device, non_blocking=True)
            oof_idx = batch["oof_idx"].to(device, non_blocking=True) if cfg.use_oof_priors else None
            teacher_z = batch["teacher_z"].to(device, non_blocking=True) if "teacher_z" in batch else None
            kd_mask = batch["kd_mask"].to(device, non_blocking=True) if "kd_mask" in batch else None
            targets = r[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                outs = model(q, c, r, t, valid, oof_idx=oof_idx) if oof_idx is not None else model(q, c, r, t, valid)
                losses = compute_any_equikt_loss(
                    outs, targets, smask, cfg, epoch=epoch, teacher_z=teacher_z, kd_mask=kd_mask
                )
                if cfg.rdrop_weight > 0.0:
                    from pykt.models.equikt_v4 import compute_isolated_rdrop_loss

                    outs_b = (
                        model(q, c, r, t, valid, oof_idx=oof_idx) if oof_idx is not None else model(q, c, r, t, valid)
                    )
                    losses_b = compute_any_equikt_loss(
                        outs_b, targets, smask, cfg, epoch=epoch, teacher_z=teacher_z, kd_mask=kd_mask
                    )
                    rdrop_kl = compute_isolated_rdrop_loss(outs, outs_b, smask)
                    total_loss = 0.5 * (losses["total"] + losses_b["total"]) + float(cfg.rdrop_weight) * rdrop_kl
                else:
                    total_loss = losses["total"]
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)

            for k in loss_sums:
                loss_sums[k] += float(losses[k].item())
            n_batches += 1

        # Fast validation on raw weights (~0.4s)
        if use_per_tower:
            u_v, _, y_v, p_v, tp_v = evaluate_full_sequences_with_towers(
                model, val_recs, cfg.max_concepts, device=device, batch_size=32
            )
        else:
            u_v, _, y_v, p_v = evaluate_full_sequences(model, val_recs, cfg.max_concepts, device=device, batch_size=32)
            tp_v = {}
        vm = fast_val_metrics(u_v, y_v, p_v)
        score = vm["pooled"] + (0.5 * vm["macro"] - 0.5 * vm["std"] if select_metric == "balanced" else 0.0)

        if use_per_tower:
            full_sd_cpu = None
            for tk in tower_names:
                if tk not in tp_v:
                    continue
                tvm = fast_val_metrics(u_v, y_v, tp_v[tk])
                t_sc = tvm["pooled"] + (0.5 * tvm["macro"] - 0.5 * tvm["std"] if select_metric == "balanced" else 0.0)
                if t_sc > tower_best_raw[tk][0] + 1e-5:
                    tower_best_raw[tk] = (t_sc, epoch)
                heap = tower_top_k[tk]
                if len(heap) < swa_top_k or t_sc > heap[-1][0]:
                    if full_sd_cpu is None:
                        full_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    pref = f"{tk}."
                    sub_sd = {k: v for k, v in full_sd_cpu.items() if k.startswith(pref)}
                    heap.append((t_sc, epoch, sub_sd))
                    heap.sort(key=lambda x: x[0], reverse=True)
                    tower_top_k[tk] = heap[:swa_top_k]

        # Also validate EMA weights if active
        ema_vm = None
        if ema is not None and epoch >= 3:
            raw_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema_sd = ema.state_dict_like(model)
            model.load_state_dict(ema_sd)
            if use_per_tower:
                u_e, _, y_e, p_e, tp_e = evaluate_full_sequences_with_towers(
                    model, val_recs, cfg.max_concepts, device=device, batch_size=32
                )
            else:
                u_e, _, y_e, p_e = evaluate_full_sequences(
                    model, val_recs, cfg.max_concepts, device=device, batch_size=32
                )
                tp_e = {}
            ema_vm = fast_val_metrics(u_e, y_e, p_e)
            ema_score = ema_vm["pooled"] + (
                0.5 * ema_vm["macro"] - 0.5 * ema_vm["std"] if select_metric == "balanced" else 0.0
            )
            if ema_score > best_ema_score + 1e-5:
                best_ema_score = ema_score
                best_ema_epoch = epoch
                best_ema_state = ema_sd
            if use_per_tower:
                for tk in tower_names:
                    if tk not in tp_e:
                        continue
                    tvm = fast_val_metrics(u_e, y_e, tp_e[tk])
                    t_sc = tvm["pooled"] + (
                        0.5 * tvm["macro"] - 0.5 * tvm["std"] if select_metric == "balanced" else 0.0
                    )
                    if t_sc > tower_best_ema[tk][0] + 1e-5:
                        pref = f"{tk}."
                        sub_sd = {k: v.clone() for k, v in ema_sd.items() if k.startswith(pref)}
                        tower_best_ema[tk] = (t_sc, epoch, sub_sd)
            model.load_state_dict(raw_backup)

        ep_dt = time.perf_counter() - ep_t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sums["total"] / max(1, n_batches),
                "val_pooled": vm["pooled"],
                "val_macro": vm["macro"],
                "val_std": vm["std"],
                "val_range": vm["range"],
                "val_bce": vm["bce"],
                "ema_pooled": ema_vm["pooled"] if ema_vm else None,
                "ema_macro": ema_vm["macro"] if ema_vm else None,
                "ema_std": ema_vm["std"] if ema_vm else None,
                "sec": ep_dt,
            }
        )

        if len(top_checkpoints) < swa_top_k or score > top_checkpoints[-1][0]:
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_checkpoints.append((score, epoch, state_cpu))
            top_checkpoints.sort(key=lambda x: x[0], reverse=True)
            top_checkpoints = top_checkpoints[:swa_top_k]

        if score > best_score + 1e-5:
            best_score = score
            best_epoch = epoch

        best_any_ep = max(best_epoch, best_ema_epoch)
        if use_per_tower:
            t_max_ep = max(
                [tower_best_raw[tk][1] for tk in tower_names]
                + [tower_best_ema[tk][1] for tk in tower_names if tower_best_ema[tk][2] is not None]
                + [best_any_ep]
            )
            best_any_ep = max(best_any_ep, t_max_ep)
        if epoch == 1 or epoch % 5 == 0 or epoch == best_epoch or epoch == best_ema_epoch:
            ema_str = (
                f" | ema={ema_vm['pooled']:.6f}/{ema_vm['macro']:.5f}/s={ema_vm['std']:.5f}" if ema_vm else ""
            )
            print(
                f"Ep {epoch:02d}/{num_epochs} ({ep_dt:.1f}s) | loss={loss_sums['total']/max(1,n_batches):.4f} "
                f"| val={vm['pooled']:.6f} m={vm['macro']:.6f} s={vm['std']:.6f} r={vm['range']:.5f} bce={vm['bce']:.5f}"
                f"{ema_str} | best={best_epoch}/{best_ema_epoch}",
                flush=True,
            )

        if epoch - best_any_ep >= patience:
            print(f"Early stopping at epoch {epoch} (best_raw={best_epoch}, best_ema={best_ema_epoch})", flush=True)
            break

    best_state = top_checkpoints[0][2]
    swa_state = average_state_dicts([x[2] for x in top_checkpoints])
    swa_epochs = [x[1] for x in top_checkpoints]

    variants = [("best", best_state), ("swa", swa_state)]
    if best_ema_state is not None:
        variants.append(("ema", best_ema_state))
        variants.append(("soup", average_state_dicts([swa_state, best_ema_state])))
    if use_per_tower:
        async_swa = copy.deepcopy(swa_state)
        per_t_info = {}
        for tk in tower_names:
            if tower_top_k[tk]:
                t_avg = average_state_dicts([x[2] for x in tower_top_k[tk]])
                async_swa.update(t_avg)
                per_t_info[tk] = {"swa_epochs": [x[1] for x in tower_top_k[tk]], "ema_epoch": tower_best_ema[tk][1]}
        variants.append(("async_swa", async_swa))
        if best_ema_state is not None and all(tower_best_ema[tk][2] is not None for tk in tower_names):
            async_ema = copy.deepcopy(best_ema_state)
            for tk in tower_names:
                async_ema.update(tower_best_ema[tk][2])
            variants.append(("async_ema", async_ema))
            variants.append(("async_soup", average_state_dicts([async_swa, async_ema])))
        print(f"[Per-Tower Async Selection] {per_t_info}", flush=True)

    results: Dict[str, Any] = {
        "dataset": dataset_name,
        "fold": fold,
        "seed": seed,
        "n_params": n_params,
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "swa_epochs": swa_epochs,
        "best_ema_epoch": best_ema_epoch,
        "config": cfg.to_dict(),
        "train_args": {
            "train_mode": train_mode,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "swa_top_k": swa_top_k,
            "ema_decay": ema_decay,
            "select_metric": select_metric,
        },
        "history": history,
    }

    # Select winning checkpoint among best / swa / ema strictly on validation!
    winner_name = "swa"
    winner_score = -1e9
    winner_state = swa_state
    saved_val_preds = {}

    for variant_name, state in variants:
        model.load_state_dict(state)
        v_res = {}
        if eval_protocol in ("full", "both"):
            u_f, q_f, y_f, p_f = evaluate_full_sequences(model, val_recs, cfg.max_concepts, device=device, batch_size=32)
            s_f, _, _ = summarize_predictions(u_f, y_f, p_f)
            v_res["val_full"] = s_f
            print(format_metrics_line(f"[{variant_name}] val_full", s_f), flush=True)
            sc = s_f["pooled_auc_raw"] + (
                0.5 * s_f["primary_raw"]["macro_auc"] - 0.5 * s_f["primary_raw"]["std_ddof0"]
                if select_metric == "balanced"
                else 0.0
            )
            if sc > winner_score:
                winner_score = sc
                winner_name = variant_name
                winner_state = state
                saved_val_preds["full"] = (u_f, q_f, y_f, p_f)

        if eval_protocol == "window" and variant_name in ("swa", "soup"):
            u_w, q_w, y_w, p_w = evaluate_canonical_windows(
                model, val_recs, cfg.max_concepts, window_len=200, device=device, batch_size=256
            )
            s_w, _, _ = summarize_predictions(u_w, y_w, p_w)
            v_res["val_window"] = s_w
            print(format_metrics_line(f"[{variant_name}] val_window200", s_w), flush=True)
            saved_val_preds[f"window_{variant_name}"] = (u_w, q_w, y_w, p_w)

        results[variant_name] = v_res

    # Optional strictly DEV-calibrated simplex tower weighting (fits only M-1 scalars on DEV val_full!)
    if fit_dev_simplex and hasattr(model, "fusion") and hasattr(model.fusion, "prior_weights"):
        model.load_state_dict(winner_state)
        u_d, q_d, y_d, _, tp_d = evaluate_full_sequences_with_towers(
            model, val_recs, cfg.max_concepts, device=device, batch_size=32
        )
        if len(tp_d) == int(model.fusion.prior_weights.numel()):
            old_w = model.fusion.prior_weights.detach().cpu().numpy().copy()
            t_keys, opt_w = fit_dev_simplex_weights(tp_d, y_d, prior_w=old_w, min_w=0.05, l2_reg=0.002)
            opt_w_str = ",".join(f"{float(v):.9g}" for v in opt_w)
            opt_w_t = torch.tensor([float(x) for x in opt_w_str.split(",")], dtype=torch.float32)
            opt_w_t = opt_w_t / opt_w_t.sum().clamp_min(1e-6)
            with torch.no_grad():
                model.fusion.prior_weights.copy_(
                    opt_w_t.to(dtype=model.fusion.prior_weights.dtype, device=model.fusion.prior_weights.device)
                )
            u_s, q_s, y_s, p_s = evaluate_full_sequences(model, val_recs, cfg.max_concepts, device=device, batch_size=32)
            s_s, _, _ = summarize_predictions(u_s, y_s, p_s)
            sc_s = s_s["pooled_auc_raw"] + (
                0.5 * s_s["primary_raw"]["macro_auc"] - 0.5 * s_s["primary_raw"]["std_ddof0"]
                if select_metric == "balanced"
                else 0.0
            )
            print(
                f"[DEV-Simplex] {dict(zip(t_keys, np.round(old_w, 4)))} -> {dict(zip(t_keys, np.round(opt_w, 4)))}",
                flush=True,
            )
            print(format_metrics_line(f"[{winner_name}+simplex] val_full", s_s), flush=True)
            if sc_s > winner_score:
                winner_score = sc_s
                cfg.fusion_tower_weights = opt_w_str
                results["config"] = cfg.to_dict()
                results["dev_simplex_weights"] = {k: float(v) for k, v in zip(t_keys, opt_w)}
                results[f"{winner_name}_simplex"] = {"val_full": s_s}
                winner_name = f"{winner_name}_simplex"
                saved_val_preds["full"] = (u_s, q_s, y_s, p_s)
            else:
                with torch.no_grad():
                    model.fusion.prior_weights.copy_(
                        torch.as_tensor(old_w, dtype=model.fusion.prior_weights.dtype, device=model.fusion.prior_weights.device)
                    )
                print("[DEV-Simplex] Kept original prior_weights (no DEV balanced-score gain).", flush=True)

    # Ensure winner also has val_window if eval_protocol requests it
    if eval_protocol in ("window", "both") and f"window_{winner_name}" not in saved_val_preds:
        model.load_state_dict(winner_state)
        u_w, q_w, y_w, p_w = evaluate_canonical_windows(
            model, val_recs, cfg.max_concepts, window_len=200, device=device, batch_size=256
        )
        s_w, _, _ = summarize_predictions(u_w, y_w, p_w)
        results[winner_name]["val_window"] = s_w
        print(format_metrics_line(f"[{winner_name}] val_window200", s_w), flush=True)
        saved_val_preds[f"window_{winner_name}"] = (u_w, q_w, y_w, p_w)

    results["selected_variant"] = winner_name
    if save_preds:
        if "full" in saved_val_preds:
            u_f, q_f, y_f, p_f = saved_val_preds["full"]
            np.savez_compressed(out_dir / "val_full_preds.npz", uids=u_f, qidx=q_f, trues=y_f, preds=p_f)
        if f"window_{winner_name}" in saved_val_preds:
            u_w, q_w, y_w, p_w = saved_val_preds[f"window_{winner_name}"]
            np.savez_compressed(out_dir / "val_window_preds.npz", uids=u_w, qidx=q_w, trues=y_w, preds=p_w)

    torch.save({"config": cfg.to_dict(), "state_dict": winner_state, "variant": winner_name}, out_dir / "selected_model.pt")

    if eval_test:
        test_recs, _ = parse_quelevel_csv(dpath / "test_quelevel.csv", cfg.max_concepts, folds=None)
        model.load_state_dict(winner_state)
        test_res = {}
        if eval_protocol in ("full", "both"):
            u_tf, q_tf, y_tf, p_tf = evaluate_full_sequences(model, test_recs, cfg.max_concepts, device=device, batch_size=32)
            s_tf, _, _ = summarize_predictions(u_tf, y_tf, p_tf)
            test_res["test_full"] = s_tf
            print(format_metrics_line(f"[{winner_name}] FORMAL TEST full", s_tf), flush=True)
            if save_preds:
                np.savez_compressed(out_dir / "test_full_preds.npz", uids=u_tf, qidx=q_tf, trues=y_tf, preds=p_tf)
        if eval_protocol in ("window", "both"):
            u_tw, q_tw, y_tw, p_tw = evaluate_canonical_windows(
                model, test_recs, cfg.max_concepts, window_len=200, device=device, batch_size=256
            )
            s_tw, _, _ = summarize_predictions(u_tw, y_tw, p_tw)
            test_res["test_window"] = s_tw
            print(format_metrics_line(f"[{winner_name}] FORMAL TEST window200", s_tw), flush=True)
            if save_preds:
                np.savez_compressed(out_dir / "test_window_preds.npz", uids=u_tw, qidx=q_tw, trues=y_tw, preds=p_tw)
        results["formal_test"] = test_res

    results["elapsed_seconds"] = time.perf_counter() - t0
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="nips_task34")
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument(
        "--arch_mode",
        type=str,
        default="equikt",
        choices=[
            "equikt",
            "qikt_calibrated",
            "equiformer",
            "implicit_gru",
            "implicit_mamba",
            "implicit_akt",
            "implicit_tcn",
            "equikt_v3",
            "equikt_v3_p2",
            "equikt_v4",
            "equikt_v4_quad",
            "equikt_v5_penta",
            "equikt_v6_quad_slot",
            "equikt_v6_penta_slot",
            "implicit_slot",
        ],
    )
    p.add_argument("--emb_size", type=int, default=128)
    p.add_argument("--hidden_size", type=int, default=192)
    p.add_argument("--tower1_emb", type=int, default=256)
    p.add_argument("--tower1_dropout", type=float, default=0.35)
    p.add_argument("--tower1_hist_r_drop", type=float, default=0.03)
    p.add_argument("--tower1_lr_mult", type=float, default=1.5)
    p.add_argument("--mamba_lr_mult", type=float, default=0.75)
    p.add_argument("--fusion_delta", type=float, default=0.25)
    p.add_argument("--fusion_prior_weight", type=float, default=0.05)
    p.add_argument("--fusion_gate_tau", type=float, default=0.85)
    p.add_argument("--fusion_mean_anchor", type=float, default=0.0)
    p.add_argument("--fusion_no_raw_z", type=int, default=0)
    p.add_argument("--use_fixed_fusion", type=int, default=0)
    p.add_argument("--fusion_tower_weights", type=str, default="")
    p.add_argument("--vol_shrink_fixed", type=float, default=0.0)
    p.add_argument("--akt_emb", type=int, default=160)
    p.add_argument("--akt_heads", type=int, default=4)
    p.add_argument("--akt_layers", type=int, default=2)
    p.add_argument("--akt_dropout", type=float, default=0.30)
    p.add_argument("--akt_hist_r_drop", type=float, default=0.04)
    p.add_argument("--freeze_fusion_cal", type=int, default=0)
    p.add_argument("--vol_shrink_burst", type=float, default=0.0)
    p.add_argument("--vol_shrink_epist", type=float, default=0.0)
    p.add_argument("--vol_shrink_ema", type=float, default=0.90)
    p.add_argument("--all_tower_seq_bce", type=float, default=0.0)
    p.add_argument("--all_tower_rank", type=float, default=0.0)
    p.add_argument("--all_tower_tail_alpha", type=float, default=0.0)
    p.add_argument("--burst_hist_r_drop", type=float, default=0.0)
    p.add_argument("--loto_weight", type=float, default=0.0)
    p.add_argument("--loto_tau", type=float, default=0.5)
    p.add_argument("--loto_warmup_epochs", type=int, default=8)
    p.add_argument("--kd_alpha", type=float, default=0.0)
    p.add_argument("--kd_temp", type=float, default=1.5)
    p.add_argument("--kd_oof_path", type=str, default="")
    p.add_argument("--subfold_holdout", type=int, default=-1)
    p.add_argument("--use_v5_psych_ctx", type=int, default=0)
    p.add_argument("--akt_use_log_step", type=int, default=0)
    p.add_argument("--tcn_emb", type=int, default=160)
    p.add_argument("--tcn_dropout", type=float, default=0.35)
    p.add_argument("--tcn_hist_r_drop", type=float, default=0.04)
    p.add_argument("--use_v6_fisher_ctx", type=int, default=0)
    p.add_argument("--akt_v6_upgrade", type=int, default=0)
    p.add_argument("--t1_v6_upgrade", type=int, default=0)
    p.add_argument("--slot_emb", type=int, default=160)
    p.add_argument("--slot_num_slots", type=int, default=32)
    p.add_argument("--slot_dropout", type=float, default=0.30)
    p.add_argument("--slot_hist_r_drop", type=float, default=0.04)
    p.add_argument("--use_oof_priors", type=int, default=0)
    p.add_argument("--mamba_emb", type=int, default=224)
    p.add_argument("--mamba_layers", type=int, default=2)
    p.add_argument("--mamba_d_state", type=int, default=16)
    p.add_argument("--mamba_d_conv", type=int, default=4)
    p.add_argument("--mamba_dropout", type=float, default=0.30)
    p.add_argument("--mamba_hist_r_drop", type=float, default=0.03)
    p.add_argument("--fuse_rank_weight", type=float, default=0.08)
    p.add_argument("--use_vol_shrink", type=int, default=1)
    p.add_argument("--vol_shrink_max", type=float, default=0.25)
    p.add_argument("--tri_t3_mode", type=str, default="mamba", choices=["mamba", "akt", "tcn", "slot", "nosvd_attn"])
    p.add_argument("--tower1_use_kc_attn", type=int, default=0)
    p.add_argument("--tower1_burst_tokens", type=int, default=0)
    p.add_argument("--tower1_layers", type=int, default=1)
    p.add_argument("--pos_weight_alpha", type=float, default=0.0)
    p.add_argument("--rdrop_weight", type=float, default=0.0)
    p.add_argument("--svd_dim", type=int, default=32)
    p.add_argument("--num_attn_heads", type=int, default=4)
    p.add_argument("--num_self_layers", type=int, default=1)
    p.add_argument("--num_cross_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--hist_r_drop", type=float, default=0.05)
    p.add_argument("--use_rasch", type=int, default=1)
    p.add_argument("--use_qc_graph", type=int, default=1)
    p.add_argument("--use_svd_mirt", type=int, default=1)
    p.add_argument("--use_irt_anchor", type=int, default=1)
    p.add_argument("--use_attn_branch", type=int, default=1)
    p.add_argument("--use_gru_branch", type=int, default=1)
    p.add_argument("--use_prefix_features", type=int, default=1)
    p.add_argument("--use_session_features", type=int, default=1)
    p.add_argument("--use_time_features", type=int, default=1)
    p.add_argument("--use_reliability_gate", type=int, default=1)
    p.add_argument("--use_item_prior_init", type=int, default=1)
    p.add_argument("--use_3pl_cal", type=int, default=0)
    p.add_argument("--aux_weight", type=float, default=0.35)
    p.add_argument("--seq_bce_weight", type=float, default=0.20)
    p.add_argument("--rank_loss_weight", type=float, default=0.12)
    p.add_argument("--tail_alpha", type=float, default=0.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--train_mode", type=str, default="random_window")
    p.add_argument("--seq_len", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=2e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--swa_top_k", type=int, default=3)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--eval_protocol", type=str, default="both", choices=["window", "full", "both"])
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--select_metric", type=str, default="pooled", choices=["pooled", "balanced"])
    p.add_argument("--per_tower_select", type=int, default=0)
    p.add_argument("--fit_dev_simplex", type=int, default=0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = EquiKTConfig(
        num_q=10,
        num_c=10,
        emb_size=args.emb_size,
        hidden_size=args.hidden_size,
        svd_dim=args.svd_dim,
        num_attn_heads=args.num_attn_heads,
        num_self_layers=args.num_self_layers,
        num_cross_layers=args.num_cross_layers,
        dropout=args.dropout,
        hist_r_drop=args.hist_r_drop,
        arch_mode=args.arch_mode,
        use_rasch=bool(args.use_rasch),
        use_qc_graph=bool(args.use_qc_graph),
        use_svd_mirt=bool(args.use_svd_mirt),
        use_irt_anchor=bool(args.use_irt_anchor),
        use_attn_branch=bool(args.use_attn_branch),
        use_gru_branch=bool(args.use_gru_branch),
        use_prefix_features=bool(args.use_prefix_features),
        use_session_features=bool(args.use_session_features),
        use_time_features=bool(args.use_time_features),
        use_reliability_gate=bool(args.use_reliability_gate),
        use_item_prior_init=bool(args.use_item_prior_init),
        use_3pl_cal=bool(args.use_3pl_cal),
        aux_weight=args.aux_weight,
        seq_bce_weight=args.seq_bce_weight,
        rank_loss_weight=args.rank_loss_weight,
        tail_alpha=args.tail_alpha,
        label_smoothing=args.label_smoothing,
        tower1_emb=args.tower1_emb,
        tower1_dropout=args.tower1_dropout,
        tower1_hist_r_drop=args.tower1_hist_r_drop,
        fusion_delta=args.fusion_delta,
        fusion_prior_weight=args.fusion_prior_weight,
        use_oof_priors=bool(args.use_oof_priors),
        mamba_emb=args.mamba_emb,
        mamba_layers=args.mamba_layers,
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_dropout=args.mamba_dropout,
        mamba_hist_r_drop=args.mamba_hist_r_drop,
        fuse_rank_weight=args.fuse_rank_weight,
        use_vol_shrink=bool(args.use_vol_shrink),
        vol_shrink_max=args.vol_shrink_max,
        tri_t3_mode=args.tri_t3_mode,
        tower1_use_kc_attn=bool(args.tower1_use_kc_attn),
        tower1_burst_tokens=bool(args.tower1_burst_tokens),
        tower1_layers=args.tower1_layers,
        pos_weight_alpha=args.pos_weight_alpha,
        rdrop_weight=args.rdrop_weight,
        fusion_gate_tau=args.fusion_gate_tau,
        fusion_mean_anchor=args.fusion_mean_anchor,
        fusion_no_raw_z=bool(args.fusion_no_raw_z),
        use_fixed_fusion=bool(args.use_fixed_fusion),
        fusion_tower_weights=args.fusion_tower_weights,
        vol_shrink_fixed=args.vol_shrink_fixed,
        akt_emb=args.akt_emb,
        akt_heads=args.akt_heads,
        akt_layers=args.akt_layers,
        akt_dropout=args.akt_dropout,
        akt_hist_r_drop=args.akt_hist_r_drop,
        freeze_fusion_cal=bool(args.freeze_fusion_cal),
        vol_shrink_burst=args.vol_shrink_burst,
        vol_shrink_epist=args.vol_shrink_epist,
        vol_shrink_ema=args.vol_shrink_ema,
        all_tower_seq_bce=args.all_tower_seq_bce,
        all_tower_rank=args.all_tower_rank,
        all_tower_tail_alpha=args.all_tower_tail_alpha,
        burst_hist_r_drop=args.burst_hist_r_drop,
        loto_weight=args.loto_weight,
        loto_tau=args.loto_tau,
        loto_warmup_epochs=args.loto_warmup_epochs,
        kd_alpha=args.kd_alpha,
        kd_temp=args.kd_temp,
        use_v5_psych_ctx=bool(args.use_v5_psych_ctx),
        akt_use_log_step=bool(args.akt_use_log_step),
        tcn_emb=args.tcn_emb,
        tcn_dropout=args.tcn_dropout,
        tcn_hist_r_drop=args.tcn_hist_r_drop,
        use_v6_fisher_ctx=bool(args.use_v6_fisher_ctx),
        akt_v6_upgrade=bool(args.akt_v6_upgrade),
        t1_v6_upgrade=bool(args.t1_v6_upgrade),
        slot_emb=args.slot_emb,
        slot_num_slots=args.slot_num_slots,
        slot_dropout=args.slot_dropout,
        slot_hist_r_drop=args.slot_hist_r_drop,
    )
    train_and_eval(
        dataset_name=args.dataset,
        fold=args.fold,
        seed=args.seed,
        cfg=cfg,
        out_dir=args.out_dir,
        train_mode=args.train_mode,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        swa_top_k=args.swa_top_k,
        ema_decay=args.ema_decay,
        eval_protocol=args.eval_protocol,
        eval_test=args.eval_test,
        select_metric=args.select_metric,
        tower1_lr_mult=args.tower1_lr_mult,
        mamba_lr_mult=args.mamba_lr_mult,
        subfold_holdout=args.subfold_holdout,
        kd_oof_path=args.kd_oof_path,
        per_tower_select=bool(args.per_tower_select),
        fit_dev_simplex=bool(args.fit_dev_simplex),
    )


if __name__ == "__main__":
    main()
