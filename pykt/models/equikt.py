"""EquiKT v2: Strictly-Causal Equitable & Calibrated Dual-Path Knowledge Tracing.

Built from first principles to simultaneously optimize:
  1) Overall pooled AUC (windowauclate_mean / exact float64)
  2) Per-student average (Macro) AUC
  3) Low student-level AUC standard deviation (ddof=0)
  4) Low student-level AUC range & compressed tails

Key first-principles components (all individually ablatable):
  - Multi-KC Attention + Rasch Structural Encoder + Optional Q-C Bipartite Graph Smoothing
  - Strictly Train-Fold-Only SVD MIRT Latent Factors & Closed-Form Kernel Shrinkage MIRT Residual
  - Strictly Pre-Response Behavioral, Temporal, & Within-Session Prefix Context
  - Dual-Stream Causal Sequence Encoder:
      * Stream A: Dual-Branch Residual GRU (Question Interaction + Concept Mastery) + Factorized Bilinear Readout
      * Stream B: Causal History Self-Attention + Causal Forgetting & Structural-Match Cross-Attention
        (step decay, causal time decay, exact KC overlap, Q repeat match, SVD cognitive similarity, same-session bias)
  - Calibrated Additive 1PL-Rasch/MIRT Anchor + Reliability-Gated Convex Branch Fusion
  - Training-time History Response Noise Injection (reduces gambler's chasing on noisy/guessing students)
  - Equitable Student-Aware Loss (Pooled + Sequence-Balanced BCE + Smooth Within-Sequence Pairwise Ranking + Aux)

Strict pre-response causality guarantee:
  At target position t (predicting r_t), ONLY (q_<=t, c_<=t, r_<t, t_<t) are accessed.
  Neither current/future responses r_>=t nor current/future timestamps t_>=t enter any computation for target t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EquiKTConfig:
    num_q: int
    num_c: int
    max_concepts: int = 4
    emb_size: int = 128
    hidden_size: int = 192
    svd_dim: int = 32
    num_attn_heads: int = 4
    num_self_layers: int = 1
    num_cross_layers: int = 1
    dropout: float = 0.30
    hist_r_drop: float = 0.05
    has_timestamps: bool = True
    # Architectural switches for surgical matched ablations
    arch_mode: str = "equikt"  # "equikt", "qikt_calibrated", "equiformer"
    use_rasch: bool = True
    use_qc_graph: bool = True
    use_svd_mirt: bool = True
    use_irt_anchor: bool = True
    use_attn_branch: bool = True
    use_gru_branch: bool = True
    use_prefix_features: bool = True
    use_session_features: bool = True
    use_time_features: bool = True
    use_reliability_gate: bool = True
    use_item_prior_init: bool = True
    use_3pl_cal: bool = False
    global_prior_rate: float = 0.534
    # Loss hyperparameters
    aux_weight: float = 0.35
    seq_bce_weight: float = 0.20
    rank_loss_weight: float = 0.12
    rank_margin_scale: float = 1.0
    tail_alpha: float = 0.0
    label_smoothing: float = 0.0
    # EquiKT v3 (Decoupled Implicit-Explicit Dual-Tower) hyperparameters
    tower1_emb: int = 256
    tower1_dropout: float = 0.35
    tower1_hist_r_drop: float = 0.03
    fusion_delta: float = 0.25
    fusion_prior_weight: float = 0.05
    # EquiKT v4 (P0 OOF-SVD + P1 Tri-Tower Mamba + P2 Volatility Shrinkage & Fuse-Rank)
    use_oof_priors: bool = False
    mamba_emb: int = 224
    mamba_layers: int = 2
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_dropout: float = 0.30
    mamba_hist_r_drop: float = 0.03
    fuse_rank_weight: float = 0.08
    use_vol_shrink: bool = True
    vol_shrink_max: float = 0.25
    tri_t3_mode: str = "mamba"  # "mamba" or "nosvd_attn"
    # P3 (Enhanced Implicit Tower 1) & P4 (Position-Aligned Weighting + Gradient-Isolated R-Drop)
    tower1_use_kc_attn: bool = False
    tower1_burst_tokens: bool = False
    tower1_layers: int = 1
    pos_weight_alpha: float = 0.0
    rdrop_weight: float = 0.0
    # Debiased fusion gate controls (prevents in-sample stacking bias toward faster-memorizing towers)
    fusion_gate_tau: float = 0.85
    fusion_mean_anchor: float = 0.0
    fusion_no_raw_z: bool = False
    use_fixed_fusion: bool = False
    fusion_tower_weights: str = ""  # comma-separated prior weights e.g. "0.41,0.43,0.16"
    vol_shrink_fixed: float = 0.0
    # Pure Implicit AKT-style Monotonic-Decay Transformer Tower
    akt_emb: int = 160
    akt_heads: int = 4
    akt_layers: int = 2
    akt_dropout: float = 0.30
    akt_hist_r_drop: float = 0.04
    # EquiKT v5: Zero-inflation calibration, analytical burst/epistemic shrinkage, all-tower fairness,
    # burst-aware history response dropout, confidence-gated LOTO outlier suppression, and OOF-KD
    freeze_fusion_cal: bool = False
    vol_shrink_burst: float = 0.0
    vol_shrink_epist: float = 0.0
    vol_shrink_ema: float = 0.90
    all_tower_seq_bce: float = 0.0
    all_tower_rank: float = 0.0
    all_tower_tail_alpha: float = 0.0
    burst_hist_r_drop: float = 0.0
    loto_weight: float = 0.0
    loto_tau: float = 0.5
    loto_warmup_epochs: int = 8
    kd_alpha: float = 0.0
    kd_temp: float = 1.5
    # EquiKT v5 structural upgrades (strictly opt-in, 100% backwards-compatible)
    use_v5_psych_ctx: bool = False
    akt_use_log_step: bool = False
    tcn_emb: int = 160
    tcn_dropout: float = 0.35
    tcn_hist_r_drop: float = 0.04
    # EquiKT v6 first-principles upgrades (strictly opt-in, 100% backwards-compatible)
    use_v6_fisher_ctx: bool = False
    akt_v6_upgrade: bool = False
    t1_v6_upgrade: bool = False
    slot_emb: int = 160
    slot_num_slots: int = 32
    slot_dropout: float = 0.30
    slot_hist_r_drop: float = 0.04

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply_causal_hist_r_drop(
    r: torch.Tensor,
    t: torch.Tensor,
    valid: torch.Tensor,
    base_drop: float,
    burst_drop: float,
    has_timestamps: bool,
    training: bool,
) -> torch.Tensor:
    """Strictly causal training-only history response noise (higher dropout on rapid-guessing dt==0 bursts).

    At past step s, burst indicator uses ONLY t[s] - t[s-1] (both strictly < target step).
    Never runs at eval time (zero inference overhead, exact 0.0 pre-response causality).
    """
    r_hist = r.float()
    if not training or (base_drop <= 0.0 and burst_drop <= 0.0):
        return r_hist
    p_drop = torch.full_like(r_hist, float(base_drop))
    if burst_drop > 0.0 and has_timestamps:
        prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
        prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid
        is_burst = ((t - prev_t).clamp_min(0) == 0) & prev_valid
        p_drop = (p_drop + float(burst_drop) * is_burst.float()).clamp(0.0, 0.5)
    drop_mask = torch.rand_like(r_hist) < p_drop
    return torch.where(drop_mask, torch.full_like(r_hist, 0.5), r_hist)


def _shift_right_cumsum(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal exclusive prefix sum: out[:, t] = sum_{s < t} x[:, s]."""
    cs = x.cumsum(dim=1)
    zeros = torch.zeros_like(cs[:, :1])
    return torch.cat([zeros, cs[:, :-1]], dim=1)


def _window_sum_exclusive(x: torch.Tensor, win: int) -> torch.Tensor:
    """Strictly causal exclusive sliding-window sum over [max(0, t-win), t-1]."""
    pref = _shift_right_cumsum(x)
    if x.shape[1] <= win:
        return pref
    shifted = torch.cat([torch.zeros_like(pref[:, :win]), pref[:, :-win]], dim=1)
    return pref - shifted


def _causal_ema_exclusive(x: torch.Tensor, decay: float) -> torch.Tensor:
    """Strictly causal exclusive exponential decay sum: out[:, t] = sum_{s < t} decay^(t-1-s) * x[:, s].

    Overflow-free for arbitrary sequence lengths (only computes exp of non-positive numbers).
    Supports 2D [B, L] or 3D [B, L, K] tensors.
    """
    squeeze_last = x.ndim == 2
    x3 = x.unsqueeze(-1) if squeeze_last else x
    B, L, K = x3.shape
    dtype = x3.dtype
    if L <= 2500:
        pos = torch.arange(L, device=x3.device, dtype=torch.float32)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0) - 1.0  # t - 1 - s
        mask = dist >= 0.0
        w = torch.where(mask, torch.exp(dist.clamp_min(0.0) * math.log(decay)), torch.zeros_like(dist))
        out = torch.matmul(w.to(dtype), x3)
    else:
        xf = x3.float()
        out_steps = []
        state = torch.zeros((B, K), device=x3.device, dtype=torch.float32)
        for t_idx in range(L):
            out_steps.append(state)
            state = decay * state + xf[:, t_idx]
        out = torch.stack(out_steps, dim=1).to(dtype)
    return out.squeeze(-1) if squeeze_last else out


def _causal_ema_inclusive(x: torch.Tensor, decay: float) -> torch.Tensor:
    """Strictly causal inclusive exponential moving average: out[:, t] = (1-decay) * sum_{s <= t} decay^(t-s) * x[:, s] / norm."""
    squeeze_last = x.ndim == 2
    x3 = x.unsqueeze(-1) if squeeze_last else x
    B, L, K = x3.shape
    dtype = x3.dtype
    if L <= 2500:
        pos = torch.arange(L, device=x3.device, dtype=torch.float32)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # t - s >= 0
        mask = dist >= 0.0
        w = torch.where(mask, torch.exp(dist.clamp_min(0.0) * math.log(decay)), torch.zeros_like(dist))
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.matmul(w.to(dtype), x3)
    else:
        xf = x3.float()
        out_steps = []
        state = torch.zeros((B, K), device=x3.device, dtype=torch.float32)
        wsum = 0.0
        for t_idx in range(L):
            state = decay * state + xf[:, t_idx]
            wsum = decay * wsum + 1.0
            out_steps.append(state / wsum)
        out = torch.stack(out_steps, dim=1).to(dtype)
    return out.squeeze(-1) if squeeze_last else out


class MultiKCRaschGraphEncoder(nn.Module):
    """Question + Multi-KC encoder with Rasch variation, optional Q-C bipartite GCN, and train-only SVD factors."""

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        self.emb_size = cfg.emb_size
        self.svd_dim = cfg.svd_dim
        self.use_rasch = cfg.use_rasch
        self.use_qc_graph = cfg.use_qc_graph
        self.use_svd_mirt = cfg.use_svd_mirt

        self.q_emb = nn.Embedding(cfg.num_q, cfg.emb_size)
        self.c_emb = nn.Embedding(cfg.num_c + 1, cfg.emb_size, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        self.c_emb.weight.data[0].zero_()

        # Lightweight question-guided multi-KC attention
        self.kc_attn_q = nn.Linear(cfg.emb_size, cfg.emb_size, bias=False)
        self.kc_attn_k = nn.Linear(cfg.emb_size, cfg.emb_size, bias=False)
        self.kc_attn_v = nn.Linear(cfg.emb_size, cfg.emb_size, bias=False)

        if cfg.use_rasch:
            self.q_diff_scalar = nn.Embedding(cfg.num_q, 1)
            self.c_var_emb = nn.Embedding(cfg.num_c + 1, cfg.emb_size, padding_idx=0)
            nn.init.zeros_(self.q_diff_scalar.weight)
            nn.init.normal_(self.c_var_emb.weight, std=0.02)
            self.c_var_emb.weight.data[0].zero_()

        if cfg.use_qc_graph:
            self.graph_q_proj = nn.Linear(cfg.emb_size, cfg.emb_size, bias=False)
            self.graph_c_proj = nn.Linear(cfg.emb_size, cfg.emb_size, bias=False)
            self.graph_alpha = nn.Parameter(torch.tensor(0.25))

        if cfg.use_svd_mirt:
            self.svd_proj = nn.Linear(cfg.svd_dim, cfg.emb_size, bias=False)
            nn.init.normal_(self.svd_proj.weight, std=0.02)
            # Learnable residual over frozen train-only SVD latent skill factors
            self.svd_res = nn.Embedding(cfg.num_q, cfg.svd_dim)
            nn.init.zeros_(self.svd_res.weight)

        # Clean additive 1PL-Rasch item/concept easiness biases (NO curve-crossing 2PL multiplication!)
        self.q_bias = nn.Embedding(cfg.num_q, 1)
        self.c_bias = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.zeros_(self.q_bias.weight)
        nn.init.zeros_(self.c_bias.weight)

        if cfg.use_3pl_cal:
            # Bounded per-item guessing floor g_q in (0, 0.25) and slip s_q in (0, 0.10), init near 0
            self.q_guess_raw = nn.Embedding(cfg.num_q, 1)
            self.q_slip_raw = nn.Embedding(cfg.num_q, 1)
            nn.init.constant_(self.q_guess_raw.weight, -4.0)
            nn.init.constant_(self.q_slip_raw.weight, -4.0)

        self.q_norm = nn.LayerNorm(cfg.emb_size)
        self.c_norm = nn.LayerNorm(cfg.emb_size)
        self.emb_drop = nn.Dropout(cfg.dropout * 0.5)

        # Strictly train-fold-only buffers
        self.register_buffer("item_prior_logit", torch.zeros(cfg.num_q, dtype=torch.float32))
        self.register_buffer("item_log_cnt", torch.zeros(cfg.num_q, dtype=torch.float32))
        self.register_buffer("svd_item_vec", torch.zeros((cfg.num_q, cfg.svd_dim), dtype=torch.float32))
        self.register_buffer("qc_edge_q", torch.zeros(0, dtype=torch.long))
        self.register_buffer("qc_edge_c", torch.zeros(0, dtype=torch.long))
        self.register_buffer("q_deg", torch.ones(cfg.num_q, dtype=torch.float32))
        self.register_buffer("c_deg", torch.ones(cfg.num_c, dtype=torch.float32))
        self.has_item_prior = False
        self.has_svd = False
        self.has_qc_graph = False
        # Strictly train-time Out-Of-Fold buffers (non-persistent: never bloat saved checkpoints!)
        self.register_buffer("oof_item_prior_logit", torch.zeros(0, dtype=torch.float32), persistent=False)
        self.register_buffer("oof_svd_item_vec", torch.zeros(0, dtype=torch.float32), persistent=False)
        self.has_oof = False

    def set_oof_priors(self, oof_q_logit: np.ndarray, oof_svd_item_vec: np.ndarray) -> None:
        dev = self.item_prior_logit.device
        self.oof_item_prior_logit = torch.as_tensor(oof_q_logit, dtype=torch.float32, device=dev)
        self.oof_svd_item_vec = torch.as_tensor(oof_svd_item_vec, dtype=torch.float32, device=dev)
        self.has_oof = True

    def set_structural_priors(
        self,
        q_logit: np.ndarray,
        q_log_cnt: np.ndarray,
        svd_item_vec: Optional[np.ndarray] = None,
        qc_rows: Optional[np.ndarray] = None,
        qc_cols: Optional[np.ndarray] = None,
        init_bias: bool = True,
    ) -> None:
        dev = self.item_prior_logit.device
        t_logit = torch.as_tensor(q_logit, dtype=torch.float32, device=dev)
        t_cnt = torch.as_tensor(q_log_cnt, dtype=torch.float32, device=dev)
        self.item_prior_logit.copy_(t_logit)
        self.item_log_cnt.copy_(t_cnt)
        self.has_item_prior = True
        if init_bias:
            with torch.no_grad():
                self.q_bias.weight.squeeze(-1).copy_(t_logit)
        if svd_item_vec is not None and self.use_svd_mirt:
            self.svd_item_vec.copy_(torch.as_tensor(svd_item_vec, dtype=torch.float32, device=dev))
            self.has_svd = True
        if qc_rows is not None and qc_cols is not None and len(qc_rows) > 0 and self.use_qc_graph:
            eq = torch.as_tensor(qc_rows, dtype=torch.long, device=dev)
            ec = torch.as_tensor(qc_cols, dtype=torch.long, device=dev)
            self.qc_edge_q = eq
            self.qc_edge_c = ec
            qd = torch.zeros(self.num_q, device=dev, dtype=torch.float32)
            cd = torch.zeros(self.num_c, device=dev, dtype=torch.float32)
            qd.index_add_(0, eq, torch.ones_like(eq, dtype=torch.float32))
            cd.index_add_(0, ec, torch.ones_like(ec, dtype=torch.float32))
            self.q_deg.copy_(qd.clamp_min(1.0))
            self.c_deg.copy_(cd.clamp_min(1.0))
            self.has_qc_graph = True

    def _compute_graph_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """1-hop normalized bipartite Q <-> C graph propagation (lightweight, exact, DenoiseKT-inspired)."""
        q_table = self.q_emb.weight  # [Q, D]
        c_table = self.c_emb.weight[1:]  # [C, D]
        if not (self.use_qc_graph and self.has_qc_graph and self.qc_edge_q.numel() > 0):
            return q_table, self.c_emb.weight

        # Message Q -> C
        q_src = self.graph_q_proj(q_table)[self.qc_edge_q]
        c_msg = torch.zeros_like(c_table, dtype=q_src.dtype)
        c_msg.index_add_(0, self.qc_edge_c, q_src)
        c_msg = c_msg / self.c_deg.unsqueeze(-1).to(q_src.dtype)
        c_smooth = c_table.to(q_src.dtype) + self.graph_alpha.to(q_src.dtype) * c_msg

        # Message C -> Q (from smoothed concepts!)
        c_src = self.graph_c_proj(c_smooth)[self.qc_edge_c]
        q_msg = torch.zeros_like(q_table, dtype=c_src.dtype)
        q_msg.index_add_(0, self.qc_edge_q, c_src)
        q_msg = q_msg / self.q_deg.unsqueeze(-1).to(c_src.dtype)
        q_smooth = q_table.to(c_src.dtype) + self.graph_alpha.to(c_src.dtype) * q_msg

        c_pad = torch.cat([self.c_emb.weight[:1].to(c_smooth.dtype), c_smooth], dim=0)
        return q_smooth, c_pad

    def forward(
        self, q: torch.Tensor, c: torch.Tensor, oof_idx: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)

        q_table, c_table = self._compute_graph_tables()
        e_q_id = F.embedding(q, q_table)  # [B, L, D]
        e_c_all = F.embedding(c_idx, c_table)  # [B, L, K, D]
        e_c_mean = (e_c_all * c_valid.unsqueeze(-1).to(e_c_all.dtype)).sum(dim=2) / c_cnt.to(e_c_all.dtype)

        # Multi-KC attention pooling
        attn_q = self.kc_attn_q(e_q_id).unsqueeze(2)
        attn_k = self.kc_attn_k(e_c_all)
        attn_v = self.kc_attn_v(e_c_all)
        scores = (attn_q * attn_k).sum(dim=-1) / math.sqrt(self.emb_size)
        scores = scores.masked_fill(~c_valid, -1e4)
        weights = F.softmax(scores, dim=-1) * c_valid.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        e_c_att = (weights.unsqueeze(-1) * attn_v).sum(dim=2)
        e_c = self.emb_drop(self.c_norm(e_c_mean + 0.5 * e_c_att))

        u_raw = e_q_id + e_c
        if self.use_rasch:
            mu_q = self.q_diff_scalar(q)
            v_c_all = self.c_var_emb(c_idx)
            v_c = (v_c_all * c_valid.unsqueeze(-1).to(v_c_all.dtype)).sum(dim=2) / c_cnt.to(v_c_all.dtype)
            u_raw = u_raw + mu_q * v_c

        use_oof_now = (
            self.training
            and self.has_oof
            and oof_idx is not None
            and self.oof_item_prior_logit.numel() > 0
            and bool((oof_idx >= 0).all().item())
        )

        svd_vec = None
        if self.use_svd_mirt:
            if use_oof_now and self.oof_svd_item_vec.numel() > 0:
                svd_base = self.oof_svd_item_vec[oof_idx.unsqueeze(1), q].to(e_q_id.dtype)
            else:
                svd_base = self.svd_item_vec[q].to(e_q_id.dtype)  # [B, L, svd_dim]
            svd_vec = F.normalize(svd_base + 0.25 * torch.tanh(self.svd_res(q)), dim=-1, eps=1e-6)
            u_raw = u_raw + self.svd_proj(svd_base)
        else:
            svd_vec = torch.zeros((*q.shape, 1), device=q.device, dtype=e_q_id.dtype)

        u_q = self.emb_drop(self.q_norm(u_raw))

        b_q = self.q_bias(q).squeeze(-1)
        b_c_all = self.c_bias(c_idx).squeeze(-1)
        b_c = (b_c_all * c_valid.to(b_c_all.dtype)).sum(dim=-1) / c_cnt.squeeze(-1).to(b_c_all.dtype)

        if self.has_item_prior:
            if use_oof_now:
                prior_logit_q = self.oof_item_prior_logit[oof_idx.unsqueeze(1), q].to(u_q.dtype)
            else:
                prior_logit_q = self.item_prior_logit[q].to(u_q.dtype)
            p_item_prior = torch.sigmoid(prior_logit_q)
        else:
            prior_logit_q = (b_q + b_c).detach().to(u_q.dtype)
            p_item_prior = torch.sigmoid(prior_logit_q)

        out = {
            "u_q": u_q,
            "e_c": e_c,
            "b_q": b_q,
            "b_c": b_c,
            "prior_logit_q": prior_logit_q,
            "p_item_prior": p_item_prior,
            "q_log_cnt": self.item_log_cnt[q].to(u_q.dtype),
            "svd_vec": svd_vec,
        }
        if hasattr(self, "q_guess_raw"):
            out["g_q"] = 0.25 * torch.sigmoid(self.q_guess_raw(q).squeeze(-1))
            out["s_q"] = 0.10 * torch.sigmoid(self.q_slip_raw(q).squeeze(-1))
        return out


class CausalPrefixContextV2(nn.Module):
    """Fast, strictly pre-response causal behavioral, temporal, session, & SVD-MIRT prefix extractor."""

    PAST_DIM = 10
    QUERY_DIM = 27

    def __init__(self, cfg: EquiKTConfig, past_out_dim: int = 64, query_out_dim: int = 64):
        super().__init__()
        self.num_c = cfg.num_c
        self.has_timestamps = cfg.has_timestamps and cfg.use_time_features
        self.use_prefix_features = cfg.use_prefix_features
        self.use_session_features = cfg.use_session_features and self.has_timestamps
        self.use_svd_mirt = cfg.use_svd_mirt
        self.use_v5_psych_ctx = bool(cfg.use_v5_psych_ctx)
        self.use_v6_fisher_ctx = bool(cfg.use_v6_fisher_ctx)
        self.global_prior = float(cfg.global_prior_rate)

        self.past_gap_bins = 32
        self.query_gap_bins = 32
        self.query_cnt_bins = 15

        # Fast embedding tables instead of large F.one_hot allocations
        if self.has_timestamps:
            self.past_sgap_emb = nn.Embedding(self.past_gap_bins, 16)
            self.query_rgap_emb = nn.Embedding(self.query_gap_bins, 16)
            self.query_sgap_emb = nn.Embedding(self.query_gap_bins, 16)
        self.query_cnt_emb = nn.Embedding(self.query_cnt_bins, 16)

        past_in = self.PAST_DIM + (16 if self.has_timestamps else 0)
        self.past_proj = nn.Sequential(
            nn.Linear(past_in, past_out_dim),
            nn.LayerNorm(past_out_dim),
            nn.GELU(),
        )
        q_raw_dim = self.QUERY_DIM + (5 if self.use_v5_psych_ctx else 0) + (10 if self.use_v6_fisher_ctx else 0)
        query_in = q_raw_dim + 16 + (32 if self.has_timestamps else 0)
        self.query_proj = nn.Sequential(
            nn.Linear(query_in, query_out_dim),
            nn.LayerNorm(query_out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r_hist: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        p_item_prior: torch.Tensor,
        q_log_cnt: torch.Tensor,
        svd_vec: torch.Tensor,
        need_pairwise: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B, L = q.shape
        device = q.device
        dtype = p_item_prior.dtype
        v_f = valid.to(dtype)
        r_f = r_hist.to(dtype) * v_f

        # Multi-KC binary incidence M: [B, L, C]
        c_valid = (c >= 0) & valid.unsqueeze(-1)
        c_safe = c.clamp(0, self.num_c - 1)
        M = torch.zeros((B, L, self.num_c), device=device, dtype=dtype)
        M.scatter_add_(-1, c_safe, c_valid.to(dtype))
        M = M.clamp_max(1.0)
        kc_num = M.sum(dim=-1).clamp_min(1.0)

        # Strict causal mask: causal[b, t, s] = True iff s < t and valid[s] and valid[t]
        tril = torch.ones((L, L), device=device, dtype=torch.bool).tril(-1)
        causal_mask = tril.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
        causal_f = causal_mask.to(dtype)

        pos = torch.arange(L, device=device)
        log_step_dist = torch.log1p((pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0).to(dtype))

        # Exact KC overlap & Q repeat match
        kc_shared = torch.bmm(M, M.transpose(1, 2))
        kc_overlap = (kc_shared / kc_num.unsqueeze(-1)).clamp(0.0, 1.0) * causal_f
        kc_match_bool = (kc_shared > 0.5) & causal_mask
        q_match_bool = (q.unsqueeze(2) == q.unsqueeze(1)) & causal_mask
        q_match_f = q_match_bool.to(dtype)

        # Strictly-causal SVD cognitive similarity & kernel shrinkage MIRT residual
        if self.use_svd_mirt and svd_vec.shape[-1] > 1:
            svd_sim_full = torch.bmm(svd_vec, svd_vec.transpose(1, 2)) * causal_f  # [B, L, L]
        else:
            svd_sim_full = torch.zeros((B, L, L), device=device, dtype=dtype)

        # ------------------------------------------------------------------
        # 1) STRICTLY COMPLETED PAST FEATURES (sliced [:, :-1] immediately!)
        # ------------------------------------------------------------------
        surprise = (r_f - p_item_prior) * v_f
        prev_r = torch.cat([r_f[:, :1], r_f[:, :-1]], dim=1)
        prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid
        r_switch = (((r_f - prev_r).abs() > 0.25) & prev_valid).to(dtype)

        if self.has_timestamps:
            prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
            dt_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            log_dt_min = torch.log1p(dt_ms.to(dtype) / 60000.0) / 10.0
            is_burst = ((dt_ms == 0) & prev_valid).to(dtype)
            is_break = ((dt_ms >= 1800000) & prev_valid).to(dtype)  # >= 30 min session break
            sgap_past_bin = torch.where(
                prev_valid,
                (torch.round(torch.log2(dt_ms.double() / 60000.0 + 1.0)).long() + 1).clamp(0, self.past_gap_bins - 1),
                torch.zeros_like(dt_ms),
            )
            sgap_past_e = self.past_sgap_emb(sgap_past_bin) * v_f.unsqueeze(-1)
        else:
            log_dt_min = torch.zeros_like(r_f)
            is_burst = torch.zeros_like(r_f)
            is_break = torch.zeros_like(r_f)
            sgap_past_e = None

        kc_cnt_exc = (_shift_right_cumsum(M) * M).sum(dim=-1) / kc_num
        past_raw = torch.stack(
            [
                r_f,
                1.0 - r_f,
                surprise,
                r_switch,
                p_item_prior,
                q_log_cnt / 8.0,
                torch.log1p(kc_cnt_exc) / 5.0,
                log_dt_min,
                is_burst,
                is_break,
            ],
            dim=-1,
        ) * v_f.unsqueeze(-1)
        past_in = torch.cat([past_raw, sgap_past_e], dim=-1) if self.has_timestamps else past_raw
        past_emb = self.past_proj(past_in[:, :-1])  # strictly 0..L-2!

        # ------------------------------------------------------------------
        # 2) STRICTLY PRE-RESPONSE QUERY FEATURES (uses ONLY < t and (q_t, c_t)!)
        # ------------------------------------------------------------------
        hist_n = _shift_right_cumsum(v_f)
        hist_cor = _shift_right_cumsum(r_f)
        hist_surp = _shift_right_cumsum(surprise)

        stu_acc = (hist_cor + 2.0 * self.global_prior) / (hist_n + 2.0)
        stu_irt_ability = hist_surp / (hist_n + 4.0)

        n5 = _window_sum_exclusive(v_f, 5)
        n15 = _window_sum_exclusive(v_f, 15)
        n40 = _window_sum_exclusive(v_f, 40)
        acc5 = (_window_sum_exclusive(r_f, 5) + 1.0 * stu_acc) / (n5 + 1.0)
        acc15 = (_window_sum_exclusive(r_f, 15) + 2.0 * stu_acc) / (n15 + 2.0)
        acc40 = (_window_sum_exclusive(r_f, 40) + 3.0 * stu_acc) / (n40 + 3.0)
        irt15 = _window_sum_exclusive(surprise, 15) / (n15 + 3.0)

        sw_cnt = _shift_right_cumsum(r_switch)
        sw_denom = (hist_n - 1.0).clamp_min(0.0)
        stu_switch_rate = (sw_cnt + 1.5 * 0.4) / (sw_denom + 1.5)
        burst_rate_10 = _window_sum_exclusive(is_burst, 10) / n15.clamp(min=1.0, max=10.0)
        burst_rate_all = _shift_right_cumsum(is_burst) / sw_denom.clamp_min(1.0)

        # Closed-form causal SVD-MIRT shrinkage residual estimator (positive similarity weighted!)
        if self.use_svd_mirt and svd_vec.shape[-1] > 1:
            pos_sim = F.relu(svd_sim_full) * causal_f  # [B, L, L]
            sim_w_sum = pos_sim.sum(dim=-1)  # [B, L]
            mirt_num = torch.bmm(pos_sim, surprise.unsqueeze(-1)).squeeze(-1)  # [B, L]
            mirt_resid = mirt_num / (3.0 + sim_w_sum)
            mirt_support = torch.log1p(sim_w_sum) / 4.0
        else:
            mirt_resid = torch.zeros_like(r_f)
            mirt_support = torch.zeros_like(r_f)

        # Strictly-causal within-session mastery (uses sess_id[t-1] vs sess_id[s] for s < t ONLY!)
        if self.use_session_features:
            sess_id = (dt_ms >= 1800000).long().cumsum(dim=1)  # [B, L], sess_id[s] uses t[0..s] ONLY
            cur_sess = torch.cat([torch.zeros_like(sess_id[:, :1]), sess_id[:, :-1]], dim=1)  # sess_id[t-1]
            same_session = ((cur_sess.unsqueeze(2) == sess_id.unsqueeze(1)) & causal_mask).to(dtype)  # [B, L, L]
            sess_cnt = same_session.sum(dim=-1)  # [B, L]
            sess_cor = torch.bmm(same_session, r_f.unsqueeze(-1)).squeeze(-1)
            sess_surp = torch.bmm(same_session, surprise.unsqueeze(-1)).squeeze(-1)
            sess_acc = (sess_cor + 2.0 * stu_acc) / (sess_cnt + 2.0)
            sess_irt_ability = sess_surp / (sess_cnt + 3.0)
            sess_log_len = torch.log1p(sess_cnt) / 5.0
        else:
            same_session = torch.zeros((B, L, L), device=device, dtype=dtype)
            sess_acc = stu_acc
            sess_irt_ability = stu_irt_ability
            sess_log_len = torch.zeros_like(r_f)

        # Target-KC prefix statistics
        M_r = M * r_f.unsqueeze(-1)
        M_surp = M * surprise.unsqueeze(-1)
        kc_cor_exc = (_shift_right_cumsum(M_r) * M).sum(dim=-1) / kc_num
        kc_surp_exc = (_shift_right_cumsum(M_surp) * M).sum(dim=-1) / kc_num
        kc_bayes_acc = (kc_cor_exc + 2.0 * stu_acc) / (kc_cnt_exc + 2.0)
        kc_irt_resid = kc_surp_exc / (kc_cnt_exc + 2.0)

        idx_grid = pos.view(1, 1, L)
        last_kc_idx = torch.where(kc_match_bool, idx_grid, -1).amax(dim=-1)
        has_kc_hist = last_kc_idx >= 0
        safe_kc_idx = last_kc_idx.clamp_min(0)
        kc_last_r = torch.where(has_kc_hist, 2.0 * r_f.gather(1, safe_kc_idx) - 1.0, torch.zeros_like(r_f))
        kc_step_lag = torch.where(
            has_kc_hist,
            torch.log1p((pos.unsqueeze(0) - safe_kc_idx).clamp_min(0).to(dtype)) / 6.0,
            torch.ones_like(r_f),
        )

        # Target-question prefix statistics
        q_cnt_exc = q_match_f.sum(dim=-1)
        q_cor_exc = torch.bmm(q_match_f, r_f.unsqueeze(-1)).squeeze(-1)
        q_bayes_acc = (q_cor_exc + 1.0 * kc_bayes_acc) / (q_cnt_exc + 1.0)
        last_q_idx = torch.where(q_match_bool, idx_grid, -1).amax(dim=-1)
        has_q_hist = last_q_idx >= 0
        safe_q_idx = last_q_idx.clamp_min(0)
        q_last_r = torch.where(has_q_hist, 2.0 * r_f.gather(1, safe_q_idx) - 1.0, torch.zeros_like(r_f))

        # Strictly-causal pre-response clock (NEVER touches t[:, t] for target t!)
        if self.has_timestamps:
            clock_hist = prev_t
            t_minus_2 = torch.cat([prev_t[:, :1], prev_t[:, :-1]], dim=1)
            pace_valid = prev_valid & torch.cat([torch.zeros_like(prev_valid[:, :1]), prev_valid[:, :-1]], dim=1)
            prev_pace_ms = (clock_hist - t_minus_2).clamp_min(0) * pace_valid.long()
            clock_proj = clock_hist + torch.where(pace_valid, prev_pace_ms.clamp(0, 1800000), torch.zeros_like(prev_pace_ms))

            last_kc_t = t.gather(1, safe_kc_idx)
            kc_tgap_proj_ms = (clock_proj - last_kc_t).clamp_min(0) * has_kc_hist.long()
            kc_tgap_cont = torch.where(
                has_kc_hist,
                torch.log1p(kc_tgap_proj_ms.to(dtype) / 60000.0) / 10.0,
                torch.ones_like(r_f),
            )
            prev_pace_cont = torch.where(
                pace_valid,
                torch.log1p(prev_pace_ms.to(dtype) / 60000.0) / 10.0,
                torch.zeros_like(r_f),
            )
            sgap_q_bin = torch.where(
                pace_valid,
                (torch.round(torch.log2(prev_pace_ms.double() / 60000.0 + 1.0)).long() + 1).clamp(0, self.query_gap_bins - 1),
                torch.zeros_like(prev_pace_ms),
            )
            rgap_q_bin = torch.where(
                has_kc_hist,
                (torch.round(torch.log2(kc_tgap_proj_ms.double() / 60000.0 + 1.0)).long() + 1).clamp(0, self.query_gap_bins - 1),
                torch.zeros_like(kc_tgap_proj_ms),
            )
            time_q_e = torch.cat([self.query_rgap_emb(rgap_q_bin), self.query_sgap_emb(sgap_q_bin)], dim=-1) * v_f.unsqueeze(-1)
            attn_time_ms = (clock_proj.unsqueeze(2) - t.unsqueeze(1)).clamp_min(0)
            log_time_dist = torch.log1p(attn_time_ms.to(dtype) / 60000.0) * causal_f
            # Past-to-past causal time distance for self-attention: t[i] - t[j] for j <= i (strictly inside 0..L-2!)
            self_time_ms = (t[:, :-1].unsqueeze(2) - t[:, :-1].unsqueeze(1)).clamp_min(0)
            self_log_time = torch.log1p(self_time_ms.to(dtype) / 60000.0)
        else:
            kc_tgap_cont = torch.zeros_like(r_f)
            prev_pace_cont = torch.zeros_like(r_f)
            time_q_e = None
            log_time_dist = torch.zeros((B, L, L), device=device, dtype=dtype)
            self_log_time = torch.zeros((B, L - 1, L - 1), device=device, dtype=dtype)

        cnt_bin = torch.round(torch.log2(kc_cnt_exc.double() + 1.0)).long().clamp(0, self.query_cnt_bins - 1)
        cnt_e = self.query_cnt_emb(cnt_bin) * v_f.unsqueeze(-1)

        query_fields = [
            stu_acc,
            acc5,
            acc15,
            acc40,
            stu_irt_ability,
            irt15,
            stu_switch_rate,
            burst_rate_10,
            burst_rate_all,
            torch.log1p(hist_n) / 6.0,
            p_item_prior,
            q_log_cnt / 8.0,
            torch.log1p(kc_cnt_exc) / 5.0,
            kc_bayes_acc,
            kc_irt_resid,
            kc_last_r,
            kc_step_lag,
            torch.log1p(q_cnt_exc) / 4.0,
            q_bayes_acc,
            q_last_r,
            kc_tgap_cont,
            prev_pace_cont,
            mirt_resid,
            mirt_support,
            sess_acc,
            sess_irt_ability,
            sess_log_len,
        ]
        if self.use_v5_psych_ctx:
            # 5 strictly pre-response causal psychometric & burst-dynamics features:
            # 1-2) Recency-decayed per-KC mastery & IRT surprise (forgetting-aware KC mastery)
            kc_decay_w = kc_overlap * torch.exp(-0.35 * log_step_dist.unsqueeze(0)) * causal_f  # [B, L, L]
            kc_dec_sum = kc_decay_w.sum(dim=-1)
            kc_rec_acc = (torch.bmm(kc_decay_w, r_f.unsqueeze(-1)).squeeze(-1) + 2.0 * stu_acc) / (kc_dec_sum + 2.0)
            kc_rec_surp = torch.bmm(kc_decay_w, surprise.unsqueeze(-1)).squeeze(-1) / (kc_dec_sum + 2.0)
            # 3) Strictly causal consecutive past burst-streak length (< target t ONLY!)
            non_burst = is_burst < 0.5
            pos_grid = pos.unsqueeze(0).expand(B, L)
            last_nb, _ = torch.cummax(torch.where(non_burst, pos_grid, torch.zeros_like(pos_grid)), dim=1)
            streak_inc = (pos_grid - last_nb).clamp_min(0).to(dtype)
            streak_exc = torch.cat([torch.zeros_like(streak_inc[:, :1]), streak_inc[:, :-1]], dim=1)
            burst_streak_norm = torch.log1p(streak_exc) / 4.0
            # 4) Running student surprise volatility (std of past r - p_item)
            hist_surp_sq = _shift_right_cumsum(surprise * surprise)
            stu_surp_std = torch.sqrt((hist_surp_sq / (hist_n + 4.0) - stu_irt_ability * stu_irt_ability).clamp_min(1e-6))
            # 5) Student class-imbalance cue (alerts reliability gate for pos=0.92 or pos=0.18 students)
            stu_imbal = (2.0 * stu_acc - 1.0).abs()
            query_fields.extend([kc_rec_acc, kc_rec_surp, burst_streak_norm, stu_surp_std, stu_imbal])

        v6_anchor_fields: Dict[str, torch.Tensor] = {}
        if self.use_v6_fisher_ctx:
            # 10 strictly pre-response causal Fisher-IRT, Signed Multi-Scale MIRT & Semantic Temporal features:
            # Exact 1PL Fisher information per past step: I_s = p_0(q_s)*(1 - p_0(q_s))
            fisher_i = (p_item_prior * (1.0 - p_item_prior)).clamp_min(0.02) * v_f
            hist_fisher = _shift_right_cumsum(fisher_i)
            # 1) Exact 1-step Laplace/Newton-Raphson student logit ability (corrects 5.3x weight distortion!)
            fisher_theta_all = (hist_surp / (1.5 + hist_fisher)).clamp(-4.0, 4.0)
            # 2) Recency-decayed (gamma=0.90) Fisher-weighted logit ability (fast adaptation inside window)
            rec_surp_90 = _causal_ema_exclusive(surprise, 0.90)
            rec_fish_90 = _causal_ema_exclusive(fisher_i, 0.90)
            fisher_theta_rec = (rec_surp_90 / (1.0 + rec_fish_90)).clamp(-4.0, 4.0)
            # 3) Per-KC Fisher-weighted logit ability
            M_fish = M * fisher_i.unsqueeze(-1)
            kc_fish_exc = (_shift_right_cumsum(M_fish) * M).sum(dim=-1) / kc_num
            fisher_theta_kc = (kc_surp_exc / (0.8 + kc_fish_exc)).clamp(-4.0, 4.0)
            # 4) Within-session Fisher-weighted logit ability
            if self.use_session_features:
                sess_fish = torch.bmm(same_session, fisher_i.unsqueeze(-1)).squeeze(-1)
                fisher_theta_sess = (sess_surp / (1.0 + sess_fish)).clamp(-4.0, 4.0)
            else:
                fisher_theta_sess = fisher_theta_all
            # 5) Epistemic precision (log cumulative Fisher info — cold-start vs warm step indicator!)
            fisher_info_log = torch.log1p(hist_fisher) / 4.0
            # 6-7) Signed multi-scale online MIRT inner product (preserves BOTH positive & negative SVD factors!)
            if self.use_svd_mirt and svd_vec.shape[-1] > 1:
                surp_svd = surprise.unsqueeze(-1) * svd_vec  # [B, L, K]
                theta_svd_all = _shift_right_cumsum(surp_svd) / (3.0 + hist_fisher).unsqueeze(-1)
                mirt_signed_all = (theta_svd_all * svd_vec).sum(dim=-1).clamp(-4.0, 4.0)
                theta_svd_rec = _causal_ema_exclusive(surp_svd, 0.92) / (1.5 + _causal_ema_exclusive(fisher_i, 0.92)).unsqueeze(-1)
                mirt_signed_rec = (theta_svd_rec * svd_vec).sum(dim=-1).clamp(-4.0, 4.0)
            else:
                mirt_signed_all = torch.zeros_like(r_f)
                mirt_signed_rec = torch.zeros_like(r_f)
            # 8) Response-conditioned burst semantics: burst_acc - nonburst_acc (separates NIPS guessing vs Peiyou batching!)
            if self.has_timestamps:
                b_cnt = _shift_right_cumsum(is_burst)
                b_cor = _shift_right_cumsum(is_burst * r_f)
                nb_mask = (1.0 - is_burst) * v_f
                nb_cnt = _shift_right_cumsum(nb_mask)
                nb_cor = _shift_right_cumsum(nb_mask * r_f)
                burst_acc = (b_cor + 2.0 * stu_acc) / (b_cnt + 2.0)
                nonburst_acc = (nb_cor + 2.0 * stu_acc) / (nb_cnt + 2.0)
                burst_acc_gap = burst_acc - nonburst_acc
                # 9) Post-session-break accuracy shift (forgetting / warm-up signature)
                brk_cnt = _shift_right_cumsum(is_break)
                brk_cor = _shift_right_cumsum(is_break * r_f)
                post_break_acc_gap = (brk_cor + 2.0 * stu_acc) / (brk_cnt + 2.0) - stu_acc
            else:
                burst_acc_gap = torch.zeros_like(r_f)
                post_break_acc_gap = torch.zeros_like(r_f)
            # 10) Difficulty-matched kernel residual (calibrates easy vs hard item strata per student!)
            diff_k = torch.exp(-4.0 * (p_item_prior.unsqueeze(2) - p_item_prior.unsqueeze(1)).abs()) * causal_f
            diff_match_resid = (
                torch.bmm(diff_k, surprise.unsqueeze(-1)).squeeze(-1) / (2.0 + diff_k.sum(dim=-1))
            )
            query_fields.extend(
                [
                    fisher_theta_all * 0.25,
                    fisher_theta_rec * 0.25,
                    fisher_theta_kc * 0.25,
                    fisher_theta_sess * 0.25,
                    fisher_info_log,
                    mirt_signed_all * 0.5,
                    mirt_signed_rec * 0.5,
                    burst_acc_gap,
                    post_break_acc_gap,
                    diff_match_resid,
                ]
            )
            v6_anchor_fields = {
                "fisher_theta_all": fisher_theta_all[:, 1:],
                "fisher_theta_rec": fisher_theta_rec[:, 1:],
                "fisher_theta_kc": fisher_theta_kc[:, 1:],
                "fisher_theta_sess": fisher_theta_sess[:, 1:],
                "mirt_signed_all": mirt_signed_all[:, 1:],
                "mirt_signed_rec": mirt_signed_rec[:, 1:],
            }

        query_raw = torch.stack(query_fields, dim=-1) * v_f.unsqueeze(-1)  # [B, L, 27 / 32 / 42]

        if not self.use_prefix_features:
            query_raw = torch.zeros_like(query_raw)
            cnt_e = torch.zeros_like(cnt_e)

        query_in = torch.cat([query_raw, cnt_e, time_q_e], dim=-1) if self.has_timestamps else torch.cat([query_raw, cnt_e], dim=-1)
        query_emb = self.query_proj(query_in[:, 1:])  # targets 1..L-1

        vol_ctx = torch.stack(
            [
                stu_switch_rate,
                burst_rate_10,
                burst_rate_all,
                torch.log1p(hist_n) / 6.0,
                torch.log1p(kc_cnt_exc) / 5.0,
                mirt_support,
                sess_log_len,
                q_log_cnt / 8.0,
                p_item_prior,
            ],
            dim=-1,
        ) * v_f.unsqueeze(-1)  # [B, L, 9], strictly pre-response causal!

        out_dict = {
            "past_emb": past_emb,
            "query_emb": query_emb,
            "vol_ctx": vol_ctx[:, 1:],
            "stu_irt_ability": stu_irt_ability[:, 1:],
            "kc_irt_resid": kc_irt_resid[:, 1:],
            "mirt_resid": mirt_resid[:, 1:],
            "sess_irt_ability": sess_irt_ability[:, 1:],
            "causal_mask": causal_mask[:, 1:, :-1],  # [B, T, T], target t (1..L-1) -> past s (0..L-2), s < t
            "kc_overlap": kc_overlap[:, 1:, :-1],
            "q_match": q_match_f[:, 1:, :-1],
            "svd_sim": svd_sim_full[:, 1:, :-1],
            "same_session": same_session[:, 1:, :-1],
            "log_step_dist": log_step_dist[1:, :-1],
            "log_time_dist": log_time_dist[:, 1:, :-1],
            # Past-only self-attention matrices (indices 0..L-2, j <= i strictly!)
            "self_valid": valid[:, :-1],
            "self_log_step": log_step_dist[:-1, :-1],
            "self_log_time": self_log_time,
        }
        out_dict.update(v6_anchor_fields)
        return out_dict


class CausalHistorySelfAttnBlock(nn.Module):
    """Pre-LN causal self-attention over past interactions 0..L-2 with learnable forgetting decay."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.25, has_timestamps: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.has_timestamps = has_timestamps
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

        self.step_decay_raw = nn.Parameter(torch.linspace(-1.5, 1.0, n_heads))
        self.time_decay_raw = nn.Parameter(torch.linspace(-2.0, 0.5, n_heads)) if has_timestamps else None

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        self_valid: torch.Tensor,
        self_log_step: torch.Tensor,
        self_log_time: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, H, hd)
        Q = qkv[:, :, 0].transpose(1, 2)
        K = qkv[:, :, 1].transpose(1, 2)
        V = qkv[:, :, 2].transpose(1, 2)

        # Causal mask j <= i (including self so position 0 is never all-masked!)
        tril = torch.ones((T, T), device=x.device, dtype=torch.bool).tril(0)
        allowed = tril.unsqueeze(0) & self_valid.unsqueeze(1) & self_valid.unsqueeze(2)
        # Ensure diagonal is valid even on padded rows to prevent NaN softmax
        diag = torch.eye(T, device=x.device, dtype=torch.bool).unsqueeze(0)
        allowed = allowed | diag

        step_decay = F.softplus(self.step_decay_raw).view(1, H, 1, 1).to(Q.dtype)
        bias = -step_decay * self_log_step.view(1, 1, T, T).to(Q.dtype)
        if self.has_timestamps and self.time_decay_raw is not None:
            time_decay = F.softplus(self.time_decay_raw).view(1, H, 1, 1).to(Q.dtype)
            bias = bias - time_decay * self_log_time.unsqueeze(1).to(Q.dtype)
        bias = bias.masked_fill(~allowed.unsqueeze(1), -1e4)

        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=bias, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * self_valid.unsqueeze(-1).to(x.dtype)


class CausalForgettingCrossAttnBlock(nn.Module):
    """Fast SDPA strictly causal cross-attention from target queries (1..L-1) to past history (0..L-2).

    Structured inductive biases (all strictly pre-response causal):
      - Step-recency decay:     -softplus(alpha_step) * log(1 + t - s)
      - Causal time decay:      -softplus(alpha_time) * log(1 + (clock_t - t_s)/60s)
      - Exact KC overlap boost: +beta_kc * overlap(c_t, c_s)
      - Exact Q repeat boost:   +beta_q * I[q_t == q_s]
      - SVD cognitive sim:      +beta_svd * cos(v_t^{svd}, v_s^{svd})
      - Same-session boost:     +beta_sess * I[sess(s) == sess(t-1)]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.25,
        has_timestamps: bool = True,
        use_svd_mirt: bool = True,
        use_session: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.has_timestamps = has_timestamps
        self.use_svd_mirt = use_svd_mirt
        self.use_session = use_session and has_timestamps
        self.dropout_p = dropout

        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

        self.step_decay_raw = nn.Parameter(torch.linspace(-1.5, 1.0, n_heads))
        self.time_decay_raw = nn.Parameter(torch.linspace(-2.0, 0.5, n_heads)) if has_timestamps else None
        self.kc_boost = nn.Parameter(torch.linspace(0.4, 2.2, n_heads))
        self.q_boost = nn.Parameter(torch.full((n_heads,), 2.0))
        self.svd_boost = nn.Parameter(torch.linspace(0.2, 1.5, n_heads)) if use_svd_mirt else None
        self.sess_boost = nn.Parameter(torch.linspace(0.0, 1.0, n_heads)) if self.use_session else None

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_state: torch.Tensor,
        k_hist: torch.Tensor,
        v_hist: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        B, T, D = q_state.shape
        H, hd = self.n_heads, self.head_dim

        Q = self.q_proj(self.q_norm(q_state)).view(B, T, H, hd).transpose(1, 2)
        K = self.k_proj(self.kv_norm(k_hist)).view(B, T, H, hd).transpose(1, 2)
        V = self.v_proj(self.kv_norm(v_hist)).view(B, T, H, hd).transpose(1, 2)

        step_decay = F.softplus(self.step_decay_raw).view(1, H, 1, 1).to(Q.dtype)
        bias = -step_decay * ctx["log_step_dist"].view(1, 1, T, T).to(Q.dtype)
        if self.has_timestamps and self.time_decay_raw is not None:
            time_decay = F.softplus(self.time_decay_raw).view(1, H, 1, 1).to(Q.dtype)
            bias = bias - time_decay * ctx["log_time_dist"].unsqueeze(1).to(Q.dtype)
        bias = bias + self.kc_boost.view(1, H, 1, 1).to(Q.dtype) * ctx["kc_overlap"].unsqueeze(1).to(Q.dtype)
        bias = bias + self.q_boost.view(1, H, 1, 1).to(Q.dtype) * ctx["q_match"].unsqueeze(1).to(Q.dtype)
        if self.use_svd_mirt and self.svd_boost is not None:
            bias = bias + self.svd_boost.view(1, H, 1, 1).to(Q.dtype) * ctx["svd_sim"].unsqueeze(1).to(Q.dtype)
        if self.use_session and self.sess_boost is not None:
            bias = bias + self.sess_boost.view(1, H, 1, 1).to(Q.dtype) * ctx["same_session"].unsqueeze(1).to(Q.dtype)

        causal_mask = ctx["causal_mask"]  # [B, T, T]
        # Safe fallback for padded query rows (where causal_mask row is all-False) to avoid NaN softmax
        row_has_any = causal_mask.any(dim=-1, keepdim=True)  # [B, T, 1]
        safe_mask = causal_mask | (~row_has_any & torch.eye(T, device=Q.device, dtype=torch.bool).unsqueeze(0))
        bias = bias.masked_fill(~safe_mask.unsqueeze(1), -1e4)

        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=bias, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D) * row_has_any.to(Q.dtype)
        h = q_state + self.out_drop(self.out_proj(out))
        h = h + self.ffn(self.ffn_norm(h))
        return h


class EquiKT(nn.Module):
    """EquiKT v2: Strictly-Causal Calibrated Dual-Path Knowledge Tracing."""

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.emb_size
        H = cfg.hidden_size
        drop = cfg.dropout
        ctx_dim = 64

        self.encoder = MultiKCRaschGraphEncoder(cfg)
        self.context = CausalPrefixContextV2(cfg, past_out_dim=ctx_dim, query_out_dim=ctx_dim)

        if cfg.arch_mode == "qikt_calibrated":
            self.use_gru = True
            self.use_attn = False
        elif cfg.arch_mode == "equiformer":
            self.use_gru = False
            self.use_attn = True
        else:
            self.use_gru = cfg.use_gru_branch
            self.use_attn = cfg.use_attn_branch

        self.use_past_ctx = cfg.use_prefix_features or (cfg.has_timestamps and cfg.use_time_features)
        past_in_q = 2 * D + (ctx_dim if self.use_past_ctx else 0)
        past_in_c = 2 * D + (ctx_dim if self.use_past_ctx else 0)

        if self.use_gru:
            self.que_in_proj = nn.Sequential(nn.Linear(past_in_q, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(drop))
            self.kc_in_proj = nn.Sequential(nn.Linear(past_in_c, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(drop))
            self.que_gru = nn.GRU(H, H, batch_first=True)
            self.kc_gru = nn.GRU(H, H, batch_first=True)
            self.que_h_norm = nn.LayerNorm(H)
            self.kc_h_norm = nn.LayerNorm(H)
            self.gru_drop = nn.Dropout(drop)

            # Factorized Bilinear Collaborative Question Readout (5x faster, zero sparse-row lag, scales to 17k Q!)
            self.bilin_h = nn.Sequential(nn.Linear(H, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D))
            self.bilin_q = nn.Sequential(nn.Linear(2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))
            self.c_next_head = nn.Sequential(
                nn.Linear(H + 2 * D + ctx_dim, H),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(H, 1),
            )
            self.q_next_head = nn.Sequential(
                nn.Linear(H + 2 * D + ctx_dim, H),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(H, 1),
            )

        if self.use_attn:
            attn_d = H
            self.attn_q_in = nn.Sequential(nn.Linear(2 * D + ctx_dim, attn_d), nn.LayerNorm(attn_d))
            self.attn_k_in = nn.Sequential(nn.Linear(2 * D, attn_d), nn.LayerNorm(attn_d))
            v_in_dim = past_in_q + (H if self.use_gru else 0)
            self.attn_v_in = nn.Sequential(nn.Linear(v_in_dim, attn_d), nn.LayerNorm(attn_d), nn.GELU(), nn.Dropout(drop))
            self.self_blocks = nn.ModuleList(
                [
                    CausalHistorySelfAttnBlock(
                        attn_d,
                        n_heads=cfg.num_attn_heads,
                        dropout=drop,
                        has_timestamps=cfg.has_timestamps and cfg.use_time_features,
                    )
                    for _ in range(cfg.num_self_layers)
                ]
            )
            self.cross_blocks = nn.ModuleList(
                [
                    CausalForgettingCrossAttnBlock(
                        attn_d,
                        n_heads=cfg.num_attn_heads,
                        dropout=drop,
                        has_timestamps=cfg.has_timestamps and cfg.use_time_features,
                        use_svd_mirt=cfg.use_svd_mirt,
                        use_session=cfg.use_session_features,
                    )
                    for _ in range(cfg.num_cross_layers)
                ]
            )
            self.attn_head = nn.Sequential(
                nn.Linear(attn_d + 2 * D + ctx_dim, H),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(H, 1),
            )

        # Clean Additive 1PL-Rasch + MIRT + Session Anchor (ZERO curve-crossing 2PL multiplication!)
        if cfg.use_irt_anchor:
            irt_in = ctx_dim + (H if self.use_gru else 0) + (H if self.use_attn else 0)
            self.slow_theta_head = nn.Sequential(
                nn.Linear(irt_in, H // 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(H // 2, 1),
            )
            # Scales for [stu_irt_ability, kc_irt_resid, mirt_resid, sess_irt_ability]
            self.irt_stat_scale = nn.Parameter(torch.tensor([2.0, 1.0, 1.5, 0.8], dtype=torch.float32))
            if cfg.use_v6_fisher_ctx:
                # Additional Fisher-IRT & Signed Multi-Scale MIRT linear anchor scales (zero-centered residual init)
                self.irt_v6_scale = nn.Parameter(torch.tensor([0.35, 0.25, 0.25, 0.15, 0.35, 0.25], dtype=torch.float32))

        branch_names = []
        if cfg.use_irt_anchor:
            branch_names.append("irt")
        if self.use_gru:
            branch_names.extend(["bilin_q", "c_next", "q_next"])
        if self.use_attn:
            branch_names.append("attn")
        self.branch_names = branch_names
        n_branches = len(branch_names)

        if cfg.use_reliability_gate:
            gate_in = 2 * D + ctx_dim
            self.branch_gate = nn.Sequential(
                nn.Linear(gate_in, 64),
                nn.GELU(),
                nn.Dropout(drop * 0.5),
                nn.Linear(64, n_branches),
            )
            res_in = (2 * H if self.use_gru else 0) + (H if self.use_attn else 0) + 2 * D + ctx_dim
            self.residual_head = nn.Sequential(
                nn.Linear(res_in, H // 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(H // 2, 1),
            )
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)
        else:
            self.branch_logits = nn.Parameter(torch.zeros(n_branches))
            self.residual_head = None

        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(
        self,
        q_logit: np.ndarray,
        q_log_cnt: np.ndarray,
        svd_item_vec: Optional[np.ndarray] = None,
        qc_rows: Optional[np.ndarray] = None,
        qc_cols: Optional[np.ndarray] = None,
    ) -> None:
        self.encoder.set_structural_priors(
            q_logit, q_log_cnt, svd_item_vec, qc_rows, qc_cols, init_bias=self.cfg.use_item_prior_init
        )

    def set_oof_priors(self, oof_q_logit: np.ndarray, oof_svd_item_vec: np.ndarray) -> None:
        self.encoder.set_oof_priors(oof_q_logit, oof_svd_item_vec)

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        # Mild training-time history response noise (ONLY on past inputs, NEVER on targets!)
        # Teaches Bayesian noise robustness so the model doesn't chase random guesses on weak/burst students.
        r_hist = _apply_causal_hist_r_drop(
            r,
            t,
            valid,
            base_drop=self.cfg.hist_r_drop,
            burst_drop=self.cfg.burst_hist_r_drop,
            has_timestamps=bool(self.cfg.has_timestamps and self.cfg.use_time_features),
            training=self.training,
        )

        enc = self.encoder(q, c, oof_idx=oof_idx)
        ctx = self.context(
            q, c, r_hist, t, valid, enc["p_item_prior"], enc["q_log_cnt"], enc["svd_vec"], need_pairwise=self.use_attn
        )

        u_q = enc["u_q"]
        e_c = enc["e_c"]
        u_past, u_next = u_q[:, :-1], u_q[:, 1:]
        c_past, c_next = e_c[:, :-1], e_c[:, 1:]
        r_past = (r_hist[:, :-1].to(u_q.dtype) * valid[:, :-1].to(u_q.dtype)).unsqueeze(-1)
        b_item_next = enc["b_q"][:, 1:] + enc["b_c"][:, 1:]

        inter_q = torch.cat([u_past * (1.0 - r_past), u_past * r_past], dim=-1)
        inter_c = torch.cat([c_past * (1.0 - r_past), c_past * r_past], dim=-1)
        if self.use_past_ctx:
            inter_q = torch.cat([inter_q, ctx["past_emb"]], dim=-1)
            inter_c = torch.cat([inter_c, ctx["past_emb"]], dim=-1)

        query_cond = torch.cat([u_next, c_next, ctx["query_emb"]], dim=-1)
        branch_outputs: Dict[str, torch.Tensor] = {}

        que_h = None
        kc_h = None
        if self.use_gru:
            que_in = self.que_in_proj(inter_q)
            kc_in = self.kc_in_proj(inter_c)
            que_out, _ = self.que_gru(que_in)
            kc_out, _ = self.kc_gru(kc_in)
            que_h = self.gru_drop(self.que_h_norm(que_out + que_in))
            kc_h = self.gru_drop(self.kc_h_norm(kc_out + kc_in))

            # Factorized Bilinear Question Readout + explicit item easiness anchor
            bh = self.bilin_h(que_h)
            bq = self.bilin_q(torch.cat([u_next, c_next], dim=-1))
            z_bilin_q = (bh * bq).sum(dim=-1) / math.sqrt(self.cfg.emb_size) + b_item_next
            z_c_next = self.c_next_head(torch.cat([kc_h, query_cond], dim=-1)).squeeze(-1) + b_item_next
            z_q_next = self.q_next_head(torch.cat([que_h, query_cond], dim=-1)).squeeze(-1) + b_item_next

            branch_outputs["bilin_q"] = z_bilin_q
            branch_outputs["c_next"] = z_c_next
            branch_outputs["q_next"] = z_q_next

        attn_h = None
        if self.use_attn:
            q_state = self.attn_q_in(query_cond)
            k_hist = self.attn_k_in(torch.cat([u_past, c_past], dim=-1))
            v_in = torch.cat([inter_q, que_h], dim=-1) if self.use_gru else inter_q
            v_hist = self.attn_v_in(v_in)
            # First contextualize past history with strictly-causal self-attention over 0..L-2!
            for sblk in self.self_blocks:
                v_hist = sblk(v_hist, ctx["self_valid"], ctx["self_log_step"], ctx["self_log_time"])
            # Then query past history with structured forgetting & exact-match cross-attention!
            for cblk in self.cross_blocks:
                q_state = cblk(q_state, k_hist, v_hist, ctx)
            attn_h = q_state
            z_attn = self.attn_head(torch.cat([attn_h, query_cond], dim=-1)).squeeze(-1) + b_item_next
            branch_outputs["attn"] = z_attn

        if self.cfg.use_irt_anchor:
            irt_feats = [ctx["query_emb"]]
            if self.use_gru:
                irt_feats.append(kc_h)
            if self.use_attn:
                irt_feats.append(attn_h)
            theta_neural = self.slow_theta_head(torch.cat(irt_feats, dim=-1)).squeeze(-1)
            theta_stat = (
                self.irt_stat_scale[0] * ctx["stu_irt_ability"]
                + self.irt_stat_scale[1] * ctx["kc_irt_resid"]
                + self.irt_stat_scale[2] * ctx["mirt_resid"]
                + self.irt_stat_scale[3] * ctx["sess_irt_ability"]
            )
            if self.cfg.use_v6_fisher_ctx and hasattr(self, "irt_v6_scale"):
                theta_stat = theta_stat + (
                    self.irt_v6_scale[0] * ctx["fisher_theta_all"]
                    + self.irt_v6_scale[1] * ctx["fisher_theta_rec"]
                    + self.irt_v6_scale[2] * ctx["fisher_theta_kc"]
                    + self.irt_v6_scale[3] * ctx["fisher_theta_sess"]
                    + self.irt_v6_scale[4] * ctx["mirt_signed_all"]
                    + self.irt_v6_scale[5] * ctx["mirt_signed_rec"]
                )
            z_irt = b_item_next + theta_neural + theta_stat
            branch_outputs["irt"] = z_irt

        stacked = torch.stack([branch_outputs[name] for name in self.branch_names], dim=-1)
        if self.cfg.use_reliability_gate:
            weights = F.softmax(self.branch_gate(query_cond), dim=-1)
            z_fused = (weights * stacked).sum(dim=-1)
            res_parts = [query_cond]
            if self.use_gru:
                res_parts.extend([que_h, kc_h])
            if self.use_attn:
                res_parts.append(attn_h)
            z_res = 0.5 * torch.tanh(self.residual_head(torch.cat(res_parts, dim=-1)).squeeze(-1))
            logits = self.logit_scale * (z_fused + z_res) + self.logit_bias
        else:
            weights = F.softmax(self.branch_logits, dim=-1)
            z_fused = (weights * stacked).sum(dim=-1)
            logits = self.logit_scale * z_fused + self.logit_bias

        probs = torch.sigmoid(logits)
        if self.cfg.use_3pl_cal and "g_q" in enc:
            g_q = enc["g_q"][:, 1:]
            s_q = enc["s_q"][:, 1:]
            probs = (g_q + (1.0 - g_q - s_q) * probs).clamp(1e-6, 1.0 - 1e-6)
            logits = torch.logit(probs)

        return {
            "logits": logits,
            "probs": probs,
            "branches": branch_outputs,
            "vol_ctx": ctx["vol_ctx"],
            "b_stat": enc["prior_logit_q"][:, 1:],
            "same_session": ctx["same_session"],
            "causal_mask": ctx["causal_mask"],
        }


def _build_position_weights(mask_f: torch.Tensor, pos_weight_alpha: float) -> torch.Tensor:
    """Smooth eval-aligned position weight w(t) = 1 + alpha * (t / max(1, T-1)), mean-normalized over valid steps."""
    if pos_weight_alpha <= 0.0:
        return mask_f
    T = mask_f.shape[1]
    ramp = 1.0 + float(pos_weight_alpha) * torch.linspace(0.0, 1.0, T, device=mask_f.device, dtype=mask_f.dtype)
    w = mask_f * ramp.unsqueeze(0)
    return w * (mask_f.sum().clamp_min(1.0) / w.sum().clamp_min(1.0))


def compute_equikt_loss(
    outputs: Dict[str, Any],
    targets: torch.Tensor,
    smask: torch.Tensor,
    cfg: EquiKTConfig,
) -> Dict[str, torch.Tensor]:
    """Calibrated pooled + sequence-balanced BCE + smooth within-sequence pairwise ranking + aux loss."""
    logits = outputs["logits"]
    mask = smask.bool()
    y = targets.to(logits.dtype)
    y_smooth = y * (1.0 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing if cfg.label_smoothing > 0.0 else y

    elem_bce = F.binary_cross_entropy_with_logits(logits, y_smooth, reduction="none")
    mask_f = mask.to(logits.dtype)
    w_pos = _build_position_weights(mask_f, cfg.pos_weight_alpha)

    denom_all = w_pos.sum().clamp_min(1.0)
    loss_pooled = (elem_bce * w_pos).sum() / denom_all

    seq_cnt = w_pos.sum(dim=1)
    valid_seq = seq_cnt > 0
    if valid_seq.any():
        seq_bce = (elem_bce * w_pos).sum(dim=1)[valid_seq] / seq_cnt[valid_seq]
        loss_seq = seq_bce.mean()
    else:
        loss_seq = loss_pooled

    loss_main = (1.0 - cfg.seq_bce_weight) * loss_pooled + cfg.seq_bce_weight * loss_seq

    loss_rank = logits.new_zeros(())
    if cfg.rank_loss_weight > 0.0:
        pos_mask = mask & (targets > 0.5)
        neg_mask = mask & (targets <= 0.5)
        pair_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
        pair_cnt = pair_mask.to(logits.dtype).sum(dim=(1, 2))
        has_pairs = pair_cnt > 0
        if has_pairs.any():
            diff = (logits.unsqueeze(1) - logits.unsqueeze(2)) * cfg.rank_margin_scale
            pair_loss = F.softplus(diff) * pair_mask.to(logits.dtype)
            per_seq_rank = pair_loss.sum(dim=(1, 2))[has_pairs] / pair_cnt[has_pairs]
            if cfg.tail_alpha > 0.0 and per_seq_rank.numel() > 1:
                rel = per_seq_rank.detach() - per_seq_rank.detach().mean()
                w = (1.0 + cfg.tail_alpha * rel).clamp(0.7, 1.5)
                w = w / w.mean()
                loss_rank = (w * per_seq_rank).mean()
            else:
                loss_rank = per_seq_rank.mean()

    loss_aux = logits.new_zeros(())
    if cfg.aux_weight > 0.0 and outputs["branches"]:
        aux_losses = []
        for b_logits in outputs["branches"].values():
            b_bce = F.binary_cross_entropy_with_logits(b_logits, y_smooth, reduction="none")
            aux_losses.append((b_bce * w_pos).sum() / denom_all)
        loss_aux = torch.stack(aux_losses).mean()

    total = loss_main + cfg.rank_loss_weight * loss_rank + cfg.aux_weight * loss_aux
    return {
        "total": total,
        "bce_pooled": loss_pooled.detach(),
        "bce_seq": loss_seq.detach(),
        "rank": loss_rank.detach(),
        "aux": loss_aux.detach(),
    }
