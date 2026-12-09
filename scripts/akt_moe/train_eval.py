"""Unified, reproducible training + strict evaluation runner for AKT and AKTMoE.

Uses standard pyKT ``KTDataset`` and ``init_model`` so ``akt`` and ``akt_moe``
run under 100% matched training, validation selection, and strict causal
question-level evaluation protocols.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path("/root/pykt-toolkit")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pykt.datasets.data_loader import KTDataset
from pykt.models.init_model import init_model
from pykt.utils import set_seed

from eval_strict import (
    compare_against_baseline,
    evaluate_strict_questions,
    summarize_strict_frame,
)


def _free_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def _wait_for_vram(min_free_mib: int, poll_sec: int = 15) -> None:
    if min_free_mib <= 0 or not torch.cuda.is_available():
        return
    while True:
        free = _free_vram_mib()
        if free >= min_free_mib:
            print(f"[vram-ok] free={free} MiB >= required {min_free_mib} MiB", flush=True)
            return
        print(f"[vram-wait] free={free} MiB < {min_free_mib} MiB; sleeping {poll_sec}s...", flush=True)
        time.sleep(poll_sec)


def _seq_balanced_bce(preds: torch.Tensor, targets: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
    """Per-sequence mean BCE averaged uniformly across active sequences in batch."""
    losses = F.binary_cross_entropy(preds.float().clamp(1e-6, 1.0 - 1e-6), targets.float(), reduction="none")
    mask = sm.float()
    denom = mask.sum(dim=1)
    valid_seq = denom > 0
    if not valid_seq.any():
        return torch.zeros((), device=preds.device, dtype=torch.float32)
    per_seq = (losses * mask).sum(dim=1)[valid_seq] / denom[valid_seq]
    return per_seq.mean()


def _within_seq_pairwise_rank_loss(
    preds: torch.Tensor, targets: torch.Tensor, sm: torch.Tensor, margin: float = 0.0
) -> torch.Tensor:
    """Smooth pairwise logistic ranking loss within each sequence (direct AUC surrogate)."""
    eps = 1e-6
    p = preds.float().clamp(eps, 1.0 - eps)
    logits = torch.log(p / (1.0 - p))
    y = targets.float()
    m = sm.bool()

    # Pairwise comparisons within each sequence (B, L-1, L-1)
    pos_mask = m & (y > 0.5)
    neg_mask = m & (y < 0.5)
    pair_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)  # (B, L-1, L-1)
    pair_cnt = pair_mask.sum(dim=(1, 2))
    valid_seq = pair_cnt > 0
    if not valid_seq.any():
        return torch.zeros((), device=preds.device, dtype=torch.float32)

    diff = logits.unsqueeze(2) - logits.unsqueeze(1) - margin  # s_pos - s_neg
    pair_loss = F.softplus(-diff) * pair_mask.float()
    seq_rank = pair_loss.sum(dim=(1, 2))[valid_seq] / pair_cnt[valid_seq].float()
    return seq_rank.mean()


def _load_data_config(dataset_name: str) -> Dict[str, Any]:
    cfg = json.loads((REPO_ROOT / "configs/data_config.json").read_text())[dataset_name]
    cfg = copy.deepcopy(cfg)
    cfg["dpath"] = str(REPO_ROOT / "data" / dataset_name)
    return cfg


def _get_dataset_defaults(dataset_name: str, fold: int) -> Dict[str, Any]:
    """Read official AKT best hyperparameters from akt.csv if present."""
    csv_path = Path("/data/pykt-toolkit-latest/local_runs/best_params_20261104/akt.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        sub = df[(df["dataset_name"] == dataset_name) & (df["fold"] == fold)]
        if len(sub) > 0:
            row = sub.iloc[0]
            return {
                "d_model": int(row["d_model"]),
                "d_ff": int(row["d_ff"]),
                "n_blocks": int(row["n_blocks"]),
                "num_attn_heads": int(row["num_attn_heads"]),
                "dropout": float(row["dropout"]),
                "learning_rate": float(row["learning_rate"]),
            }
    # Sensible default matching nips_task34 fold 0 AKT best params
    return {
        "d_model": 64,
        "d_ff": 64,
        "n_blocks": 4,
        "num_attn_heads": 4,
        "dropout": 0.3,
        "learning_rate": 1e-3,
    }


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def _detect_assist2009_clones(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> set:
    """Detect cross-split cloned students (as audited in EquiKT report for ASSIST2009)."""
    train_sigs = {}
    for row in train_df.itertuples(index=False):
        qs = str(row.questions).split(",")
        rs = str(row.responses).split(",")
        sig = tuple(zip(qs[:20], rs[:20]))
        if len(sig) >= 10:
            train_sigs[sig] = int(row.uid)
    clones = set()
    for row in eval_df.itertuples(index=False):
        qs = str(row.questions).split(",")
        rs = str(row.responses).split(",")
        sig = tuple(zip(qs[:20], rs[:20]))
        if len(sig) >= 10 and sig in train_sigs:
            clones.add(int(row.uid))
    return clones


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--out_root", type=Path, default=Path("/data/pykt-toolkit-archive/akt_moe_study"))
    p.add_argument("--dataset", type=str, default="nips_task34")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--model_name", type=str, default="akt_moe", choices=["akt", "akt_moe"])
    p.add_argument("--baseline_dir", type=Path, default=None)

    # Backbone params (None -> pull from best_params akt.csv for dataset+fold)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--d_ff", type=int, default=None)
    p.add_argument("--n_blocks", type=int, default=None)
    p.add_argument("--num_attn_heads", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min_delta", type=float, default=1e-3)

    # MoE params (used when model_name == "akt_moe")
    p.add_argument("--moe_placement", type=str, default="retriever", choices=["none", "retriever", "all"])
    p.add_argument("--num_experts", type=int, default=4)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--use_shared_expert", type=int, default=1)
    p.add_argument("--expert_d_ff", type=int, default=None)
    p.add_argument("--routed_init_scale", type=float, default=0.5)
    p.add_argument("--router_mode", type=str, default="state", choices=["token", "state", "hierarchical"])
    p.add_argument("--router_temp", type=float, default=1.0)
    p.add_argument("--router_noise_std", type=float, default=0.0)
    p.add_argument("--traj_ema_alpha", type=float, default=0.25)
    p.add_argument("--balance_loss_weight", type=float, default=0.01)
    p.add_argument("--z_loss_weight", type=float, default=1e-4)
    p.add_argument("--use_decay_moe", type=int, default=0)
    p.add_argument("--num_decay_experts", type=int, default=4)
    p.add_argument("--head_moe_mode", type=str, default="standard", choices=["standard", "heterogeneous", "heterogeneous_v2", "mlp_moe"])
    p.add_argument("--head_num_mlp_experts", type=int, default=2)
    p.add_argument("--head_aux_weight", type=float, default=0.0)
    p.add_argument("--head_detach_experts", type=int, default=0)
    p.add_argument("--head_mlp_width", type=int, default=None)
    p.add_argument("--head_router_traj_only", type=int, default=0)
    p.add_argument("--use_state_in_head", type=int, default=-1)
    p.add_argument("--hist_r_drop", type=float, default=0.0)
    # V2 Multi-Pathway Architectural MoE flags
    p.add_argument("--moe_arch", type=str, default="v1", choices=["v1", "v2_multipath"])
    p.add_argument("--use_q_lowrank", type=int, default=0)
    p.add_argument("--q_rank", type=int, default=16)
    p.add_argument("--v2_rec_dim", type=int, default=96)
    p.add_argument("--v2_mem_dim", type=int, default=64)
    p.add_argument("--v2_weight_floor", type=float, default=0.05)
    p.add_argument("--v2_gate_detach", type=int, default=1)
    p.add_argument("--v2_experts", type=str, default="e1_e2_e3_e4", choices=["e1_e2_e3_e4", "e1_e2_e3", "e1_e2"])
    p.add_argument("--v2_fast_dropout", type=float, default=-1.0)
    p.add_argument("--v2_q_reg", type=float, default=1e-4)
    p.add_argument("--v2_gate_mode", type=str, default="full", choices=["full", "traj_trust"])
    p.add_argument("--v2_gate_noise", type=float, default=0.0)
    p.add_argument("--v2_compact_e3", type=int, default=0)
    p.add_argument("--v2_e1_std_readout", type=int, default=0)
    p.add_argument("--v2_e2_mode", type=str, default="basic", choices=["basic", "enhanced"])
    p.add_argument("--v2_e3_mode", type=str, default="basic", choices=["basic", "powerlaw"])
    p.add_argument("--v2_fast_lr_mult", type=float, default=1.0)
    p.add_argument("--v2_gate_lr_mult", type=float, default=1.0)

    # Optional P4 controlled training ablations (ALL OFF by default = 100% matched native AKT!)
    p.add_argument("--seq_bce_weight", type=float, default=0.0)
    p.add_argument("--rank_loss_weight", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--cosine_lr", type=int, default=0)

    # Execution flags
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--wait_vram_mib", type=int, default=6500)
    args = p.parse_args()

    out_dir = args.out_root / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    _wait_for_vram(args.wait_vram_mib)

    os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
    torch.set_num_threads(4)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = _load_data_config(args.dataset)
    defaults = _get_dataset_defaults(args.dataset, args.fold)

    d_model = args.d_model if args.d_model is not None else defaults["d_model"]
    d_ff = args.d_ff if args.d_ff is not None else defaults["d_ff"]
    n_blocks = args.n_blocks if args.n_blocks is not None else defaults["n_blocks"]
    num_attn_heads = args.num_attn_heads if args.num_attn_heads is not None else defaults["num_attn_heads"]
    dropout = args.dropout if args.dropout is not None else defaults["dropout"]
    lr = args.lr if args.lr is not None else defaults["learning_rate"]

    model_cfg: Dict[str, Any] = {
        "d_model": d_model,
        "d_ff": d_ff,
        "n_blocks": n_blocks,
        "num_attn_heads": num_attn_heads,
        "dropout": dropout,
        "l2": args.l2,
    }
    if args.model_name == "akt_moe":
        model_cfg.update(
            {
                "moe_placement": args.moe_placement,
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "use_shared_expert": bool(args.use_shared_expert),
                "expert_d_ff": args.expert_d_ff,
                "routed_init_scale": args.routed_init_scale,
                "router_mode": args.router_mode,
                "router_temp": args.router_temp,
                "router_noise_std": args.router_noise_std,
                "traj_ema_alpha": args.traj_ema_alpha,
                "balance_loss_weight": args.balance_loss_weight,
                "z_loss_weight": args.z_loss_weight,
                "use_decay_moe": bool(args.use_decay_moe),
                "num_decay_experts": args.num_decay_experts,
                "head_moe_mode": args.head_moe_mode,
                "head_num_mlp_experts": args.head_num_mlp_experts,
                "head_aux_weight": args.head_aux_weight,
                "head_detach_experts": bool(args.head_detach_experts),
                "head_mlp_width": args.head_mlp_width,
                "head_router_traj_only": bool(args.head_router_traj_only),
                "use_state_in_head": None if args.use_state_in_head < 0 else bool(args.use_state_in_head),
                "hist_r_drop": args.hist_r_drop,
                "moe_arch": args.moe_arch,
                "use_q_lowrank": bool(args.use_q_lowrank),
                "q_rank": args.q_rank,
                "v2_rec_dim": args.v2_rec_dim,
                "v2_mem_dim": args.v2_mem_dim,
                "v2_weight_floor": args.v2_weight_floor,
                "v2_gate_detach": bool(args.v2_gate_detach),
                "v2_experts": args.v2_experts,
                "v2_fast_dropout": None if args.v2_fast_dropout < 0.0 else args.v2_fast_dropout,
                "v2_q_reg": args.v2_q_reg,
                "v2_gate_mode": args.v2_gate_mode,
                "v2_gate_noise": args.v2_gate_noise,
                "v2_compact_e3": bool(args.v2_compact_e3),
                "v2_e1_std_readout": bool(args.v2_e1_std_readout),
                "v2_e2_mode": args.v2_e2_mode,
                "v2_e3_mode": args.v2_e3_mode,
            }
        )

    # Instantiate cleanly through official pyKT registry!
    model = init_model(args.model_name, copy.deepcopy(model_cfg), data_cfg, emb_type="qid")
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    run_config = {
        "run_name": args.run_name,
        "model_name": args.model_name,
        "dataset": args.dataset,
        "fold": args.fold,
        "seed": args.seed,
        "n_params": int(n_params),
        "model_config": model_cfg,
        "train_config": {
            "lr": lr,
            "batch_size": args.batch_size,
            "num_epochs": args.num_epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "seq_bce_weight": args.seq_bce_weight,
            "rank_loss_weight": args.rank_loss_weight,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "cosine_lr": bool(args.cosine_lr),
            "v2_fast_lr_mult": args.v2_fast_lr_mult,
            "v2_gate_lr_mult": args.v2_gate_lr_mult,
        },
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "CUDA_LAUNCH_BLOCKING": os.environ.get("CUDA_LAUNCH_BLOCKING"),
    }
    _atomic_json(out_dir / "config.json", run_config)
    print(f"[init] run={args.run_name} model={args.model_name} params={n_params:,} device={device}", flush=True)

    ckpt_path = out_dir / "best_model.ckpt"
    if not args.eval_only:
        seq_csv = str(Path(data_cfg["dpath"]) / data_cfg["train_valid_file"])
        train_folds = set(data_cfg["folds"]) - {args.fold}
        val_folds = {args.fold}
        train_ds = KTDataset(seq_csv, data_cfg["input_type"], train_folds)
        valid_ds = KTDataset(seq_csv, data_cfg["input_type"], val_folds)
        # Note: matching pyKT train_akt_mechanism.py sequential train_loader order
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        if args.model_name == "akt_moe" and hasattr(model, "get_optimizer_param_groups"):
            param_groups = model.get_optimizer_param_groups(
                lr=lr,
                weight_decay=args.weight_decay,
                v2_fast_lr_mult=args.v2_fast_lr_mult,
                v2_gate_lr_mult=args.v2_gate_lr_mult,
            )
        else:
            param_groups = model.parameters()

        if args.weight_decay > 0.0:
            optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.Adam(param_groups, lr=lr)

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=min(args.num_epochs, 80), eta_min=lr * 0.1)
            if args.cosine_lr
            else None
        )

        best_val_auc = 0.0
        best_epoch = 0
        epoch_logs = []
        t_train_start = time.perf_counter()

        for epoch in range(1, args.num_epochs + 1):
            t0 = time.perf_counter()
            model.train()
            loss_sum = 0.0
            n_batches = 0

            for batch in train_loader:
                q = batch["qseqs"].to(device, non_blocking=True)
                c = batch["cseqs"].to(device, non_blocking=True)
                r = batch["rseqs"].to(device, non_blocking=True)
                qshft = batch["shft_qseqs"].to(device, non_blocking=True)
                cshft = batch["shft_cseqs"].to(device, non_blocking=True)
                rshft = batch["shft_rseqs"].to(device, non_blocking=True)
                sm = batch["smasks"].to(device, non_blocking=True).bool()

                cc = torch.cat((c[:, 0:1], cshft), dim=1).long()
                cr = torch.cat((r[:, 0:1], rshft), dim=1).long()
                cq = torch.cat((q[:, 0:1], qshft), dim=1).long()

                optimizer.zero_grad(set_to_none=True)
                preds, reg_loss = model(cc, cr, cq)
                y_pred = preds[:, 1:]

                y_flat = torch.masked_select(y_pred, sm)
                t_flat = torch.masked_select(rshft, sm)
                loss = F.binary_cross_entropy(y_flat.double(), t_flat.double()) + reg_loss

                if args.model_name == "akt_moe":
                    loss = loss + model.compute_head_expert_aux_loss(rshft, sm)
                if args.seq_bce_weight > 0.0:
                    loss = loss + args.seq_bce_weight * _seq_balanced_bce(y_pred, rshft, sm)
                if args.rank_loss_weight > 0.0:
                    loss = loss + args.rank_loss_weight * _within_seq_pairwise_rank_loss(y_pred, rshft, sm)

                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}, batch {n_batches}")

                loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                loss_sum += float(loss.detach().item())
                n_batches += 1

            if scheduler is not None:
                scheduler.step()

            train_sec = time.perf_counter() - t0
            model.eval()
            val_y, val_p = [], []
            track_v2_experts = (
                args.model_name == "akt_moe"
                and args.moe_arch == "v2_multipath"
                and (epoch == 1 or epoch % 5 == 0)
            )
            val_exp_z = [] if track_v2_experts else None
            with torch.no_grad():
                for batch in valid_loader:
                    q = batch["qseqs"].to(device, non_blocking=True)
                    c = batch["cseqs"].to(device, non_blocking=True)
                    r = batch["rseqs"].to(device, non_blocking=True)
                    qshft = batch["shft_qseqs"].to(device, non_blocking=True)
                    cshft = batch["shft_cseqs"].to(device, non_blocking=True)
                    rshft = batch["shft_rseqs"].to(device, non_blocking=True)
                    sm = batch["smasks"].to(device, non_blocking=True).bool()

                    cc = torch.cat((c[:, 0:1], cshft), dim=1).long()
                    cr = torch.cat((r[:, 0:1], rshft), dim=1).long()
                    cq = torch.cat((q[:, 0:1], qshft), dim=1).long()
                    preds, _ = model(cc, cr, cq)
                    val_y.append(rshft[sm].cpu().numpy())
                    val_p.append(preds[:, 1:][sm].float().cpu().numpy())
                    if track_v2_experts and model.out.last_expert_logits is not None:
                        val_exp_z.append(model.out.last_expert_logits[:, 1:, :][sm].float().cpu().numpy())

            val_y_all = np.concatenate(val_y)
            val_auc = float(roc_auc_score(val_y_all, np.concatenate(val_p)))
            exp_auc_str = ""
            exp_aucs = None
            if track_v2_experts and val_exp_z:
                ez = np.concatenate(val_exp_z, axis=0)
                exp_aucs = [round(float(roc_auc_score(val_y_all, ez[:, m])), 6) for m in range(ez.shape[1])]
                exp_auc_str = " | exp=" + ",".join(f"{a:.4f}" for a in exp_aucs)
            improved = val_auc > best_val_auc + args.min_delta
            if improved:
                best_val_auc = val_auc
                best_epoch = epoch
                torch.save(model.state_dict(), ckpt_path)

            ep_rec = {
                "epoch": epoch,
                "train_loss": loss_sum / max(1, n_batches),
                "val_frag_auc": val_auc,
                "best_epoch": best_epoch,
                "best_val_auc": best_val_auc,
                "train_sec": round(train_sec, 2),
                "total_sec": round(time.perf_counter() - t0, 2),
            }
            if exp_aucs is not None:
                ep_rec["expert_val_aucs"] = exp_aucs
            epoch_logs.append(ep_rec)
            if epoch == 1 or improved or epoch % 5 == 0 or (epoch - best_epoch) >= args.patience:
                print(
                    f"Ep {epoch:03d} | loss={ep_rec['train_loss']:.5f} | val_frag={val_auc:.6f} "
                    f"| best={best_val_auc:.6f}@{best_epoch}{exp_auc_str} | {ep_rec['total_sec']:.1f}s",
                    flush=True,
                )
            if epoch - best_epoch >= args.patience:
                print(f"[early-stop] epoch={epoch}, best_epoch={best_epoch}, best_val={best_val_auc:.6f}", flush=True)
                break

        total_train_sec = time.perf_counter() - t_train_start
        _atomic_json(
            out_dir / "training_stats.json",
            {
                "completed_epochs": len(epoch_logs),
                "selected_epoch": best_epoch,
                "best_val_frag_auc": best_val_auc,
                "total_train_sec": round(total_train_sec, 2),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
                if device.type == "cuda"
                else 0.0,
            },
        )
        _atomic_json(out_dir / "epoch_metrics.json", epoch_logs)

    # Load best checkpoint for strict question-level evaluation
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    # 1. Strict Development Validation Evaluation
    t_eval = time.perf_counter()
    raw_tv = pd.read_csv(Path(data_cfg["dpath"]) / data_cfg["train_valid_original_file_quelevel"])
    raw_dev = raw_tv[raw_tv["fold"] == args.fold].copy()
    dev_frame, dev_moe_diag = evaluate_strict_questions(
        model, raw_dev, device=device, window_len=200, batch_size=args.eval_batch_size
    )
    dev_summary, dev_seq_raw, dev_seq_r4 = summarize_strict_frame(dev_frame, moe_diag=dev_moe_diag)
    dev_summary["split"] = f"dev_fold{args.fold}"
    dev_summary["eval_sec"] = round(time.perf_counter() - t_eval, 2)
    dev_summary["n_params"] = int(n_params)
    if (out_dir / "training_stats.json").exists():
        dev_summary["training"] = json.loads((out_dir / "training_stats.json").read_text())

    # Save compact compressed predictions (~1.5MB) and sequence CSV
    np.savez_compressed(
        out_dir / "dev_preds.npz",
        orirow=dev_frame["orirow"].to_numpy(dtype=np.int64),
        qidx=dev_frame["qidx"].to_numpy(dtype=np.int64),
        late_trues=dev_frame["late_trues"].to_numpy(dtype=np.int8),
        late_mean=dev_frame["late_mean"].to_numpy(dtype=np.float32),
    )
    dev_seq_raw.to_csv(out_dir / "dev_seq_raw.csv")
    dev_seq_r4.to_csv(out_dir / "dev_seq_r4.csv")

    if args.baseline_dir is not None and (args.baseline_dir / "dev_metrics.json").exists():
        base_sum = json.loads((args.baseline_dir / "dev_metrics.json").read_text())
        base_seq = pd.read_csv(args.baseline_dir / "dev_seq_raw.csv").set_index("uid")
        dev_summary["paired_vs_baseline"] = compare_against_baseline(
            base_sum, base_seq, dev_summary, dev_seq_raw, use_round4=False
        )
        base_seq_r4 = pd.read_csv(args.baseline_dir / "dev_seq_r4.csv").set_index("uid")
        dev_summary["paired_vs_baseline_r4"] = compare_against_baseline(
            base_sum, base_seq_r4, dev_summary, dev_seq_r4, use_round4=True
        )

    _atomic_json(out_dir / "dev_metrics.json", dev_summary)
    pr = dev_summary["primary_raw"]
    print(
        f"[DEV {args.run_name}] Overall={dev_summary['pooled_auc_raw']:.6f} (r4={dev_summary['windowauclate_mean_r4']:.6f}) "
        f"| Macro={pr['macro_auc']:.6f} | Std={pr['std_ddof0']:.6f} | Range={pr['range']:.6f} "
        f"| TrimR={pr['range_without_min_and_max']:.6f} | q95-05={pr['q95_minus_q05']:.6f} "
        f"| Bot10={pr['bottom10_mean']:.5f} | Top25={pr['top25_mean']:.5f} | BCE={dev_summary['bce']:.5f} "
        f"| eval={dev_summary['eval_sec']}s",
        flush=True,
    )
    if "paired_vs_baseline" in dev_summary:
        pb = dev_summary["paired_vs_baseline"]
        print(
            f"[DELTA vs BASE] dOverall={pb['pooled_delta']:+.6f} | dMacro={pb['macro_delta']:+.6f} "
            f"| dStd={pb['std_delta']:+.6f} ({pb['std_pct_reduction']:+.2f}%) "
            f"| dRange={pb['range_delta']:+.6f} ({pb['range_pct_reduction']:+.2f}%) "
            f"| dTrimR={pb['trimmed_range_delta']:+.6f} | dBot10={pb['fixed_bottom10_delta']:+.5f} "
            f"| dTop25={pb['fixed_top25_delta']:+.5f} | W/L={pb['improved']}/{pb['worsened']} "
            f"| 2Cov={pb['two_cov_base_delta']:+.6f} VarD={pb['var_delta']:+.6f} "
            f"| 4Pass={pb['all_four_targets_pass']} FullPass={pb['full_fairness_pass']}",
            flush=True,
        )

    # 2. Optional Frozen Formal Test Evaluation (ONLY for frozen final candidates!)
    if args.eval_test:
        t_test = time.perf_counter()
        raw_test = pd.read_csv(Path(data_cfg["dpath"]) / data_cfg["test_original_file_quelevel"])
        test_frame, test_moe_diag = evaluate_strict_questions(
            model, raw_test, device=device, window_len=200, batch_size=args.eval_batch_size
        )
        test_summary, test_seq_raw, test_seq_r4 = summarize_strict_frame(test_frame, moe_diag=test_moe_diag)
        test_summary["split"] = "formal_test"
        test_summary["windowauclate_mean"] = test_summary["windowauclate_mean_r4"]
        test_summary["eval_sec"] = round(time.perf_counter() - t_test, 2)

        # For ASSIST2009, also report clean de-cloned cohort metrics!
        if args.dataset == "assist2009":
            clones = _detect_assist2009_clones(raw_tv, raw_test)
            clean_frame = test_frame[~test_frame["orirow"].isin(clones)].copy()
            clean_sum, clean_seq_raw, _ = summarize_strict_frame(clean_frame, moe_diag=None)
            test_summary["assist2009_clones_removed"] = len(clones)
            test_summary["clean_decloned"] = clean_sum
            clean_seq_raw.to_csv(out_dir / "test_clean_seq_raw.csv")

        np.savez_compressed(
            out_dir / "test_preds.npz",
            orirow=test_frame["orirow"].to_numpy(dtype=np.int64),
            qidx=test_frame["qidx"].to_numpy(dtype=np.int64),
            late_trues=test_frame["late_trues"].to_numpy(dtype=np.int8),
            late_mean=test_frame["late_mean"].to_numpy(dtype=np.float32),
        )
        test_seq_raw.to_csv(out_dir / "test_seq_raw.csv")
        test_seq_r4.to_csv(out_dir / "test_seq_r4.csv")

        if args.baseline_dir is not None and (args.baseline_dir / "test_metrics.json").exists():
            b_tsum = json.loads((args.baseline_dir / "test_metrics.json").read_text())
            b_tseq = pd.read_csv(args.baseline_dir / "test_seq_r4.csv").set_index("uid")
            test_summary["paired_vs_baseline_r4"] = compare_against_baseline(
                b_tsum, b_tseq, test_summary, test_seq_r4, use_round4=True
            )
            b_tseq_raw = pd.read_csv(args.baseline_dir / "test_seq_raw.csv").set_index("uid")
            test_summary["paired_vs_baseline_raw"] = compare_against_baseline(
                b_tsum, b_tseq_raw, test_summary, test_seq_raw, use_round4=False
            )

        _atomic_json(out_dir / "test_metrics.json", test_summary)
        # Also write standard all_results.json with explicit split and windowauclate_mean
        _atomic_json(
            out_dir / "all_results.json",
            {
                "split": "formal_test",
                "dataset": args.dataset,
                "model_name": args.model_name,
                "run_name": args.run_name,
                "fold": args.fold,
                "seed": args.seed,
                "windowauclate_mean": test_summary["windowauclate_mean"],
                "pooled_auc_raw": test_summary["pooled_auc_raw"],
                "primary_r4": test_summary["primary_r4"],
                "primary_raw": test_summary["primary_raw"],
            },
        )
        tpr = test_summary["primary_r4"]
        print(
            f"[TEST {args.run_name}] windowauclate_mean={test_summary['windowauclate_mean']:.6f} "
            f"| Macro={tpr['macro_auc']:.6f} | Std={tpr['std_ddof0']:.6f} | Range={tpr['range']:.6f} "
            f"| TrimR={tpr['range_without_min_and_max']:.6f} | Bot10={tpr['bottom10_mean']:.5f} "
            f"| Top25={tpr['top25_mean']:.5f} | BCE={test_summary['bce']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
