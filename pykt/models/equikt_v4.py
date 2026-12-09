"""EquiKT v4: Decoupled Tri-Tower Knowledge Tracing (Implicit GRU + Explicit Attention + Selective SSM Mamba)
with Out-of-Fold Debiased Priors and End-to-End Causal Dynamic-Volatility Shrinkage.

Built directly from forensic residual diagnostics on EquiKT v3:
  - P0: Training-time internal sub-fold Out-of-Fold (OOF) SVD-MIRT & Item Priors eliminate
        in-sample SVD target memorization during training while keeping full orthogonal geometry.
  - P1: Third gradient-isolated orthogonal sequence family — `ImplicitMambaTower` using native
        Selective State-Space Mamba (`d_conv=4`, input-dependent continuous-time selection) with
        strictly pre-response projected clock + burst/break tokens, ZERO summary-stat shortcuts,
        and O(B*T*H) indexed 4-head calibrated readout.
  - P2: Upgraded Stop-Grad `VolatilityShrinkageFusionHead`:
        * Multi-tower bounded gate conditioned on epistemic tower disagreement (z_std, z_range)
          plus strictly causal volatility context (switch rate, burst rate, support);
        * End-to-end strictly-causal dynamic-volatility shrinkage: damps noisy fast within-student
          dynamic fluctuations toward a causal EMA of past dynamic ability while preserving 100%
          of slow student ability & static item difficulty anchor;
        * Fusion-level smooth within-sequence pairwise ranking objective directly optimizing
          student-level AUC without ever backpropagating into or destabilizing the isolated towers.

Strict pre-response causality guarantee:
  At target position t (predicting r_t), ONLY (q_<=t, c_<=t, r_<t, t_<t) enter any computation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pykt.models.equikt import (
    EquiKT,
    EquiKTConfig,
    _apply_causal_hist_r_drop,
    _build_position_weights,
    _shift_right_cumsum,
    compute_equikt_loss,
)
from pykt.models.equikt_v3 import ImplicitRecurrentTower, _log2_time_bin

try:
    from mamba_ssm import Mamba as _CudaMamba
except Exception:
    _CudaMamba = None


class CausalMambaBlock(nn.Module):
    """Pre-LN Residual Selective State-Space Mamba block (CUDA fused Mamba + CPU strict-causal fallback)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, dropout: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.d_conv = d_conv
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        if _CudaMamba is not None:
            self.mamba = _CudaMamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2)
        else:
            self.mamba = None
        # Strict-causal CPU fallback (depthwise left-padded Conv1d + GRU) used ONLY when x is on CPU
        self.cpu_conv = nn.Conv1d(d_model, d_model, kernel_size=d_conv, groups=d_model, padding=0)
        self.cpu_gru = nn.GRU(d_model, d_model, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.mamba is not None and x.is_cuda:
            out = self.mamba(h)
        else:
            # Strictly causal left padding (d_conv - 1 on left, 0 on right!)
            hc = h.transpose(1, 2)
            hc = F.pad(hc, (self.d_conv - 1, 0))
            hc = F.silu(self.cpu_conv(hc)).transpose(1, 2)
            out, _ = self.cpu_gru(hc)
        return x + self.drop(out)


class ImplicitMambaTower(nn.Module):
    """Tower 3: Pure Implicit Dual-Stream Selective State-Space Mamba + Projected Clock + Calibrated 4-Head Readout.

    ZERO explicit prefix accuracy / MIRT / session summary statistics.
    Distinct sequence-modeling family from both GRU (Tower 1) and Softmax Attention (Tower 2).
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        D = cfg.mamba_emb
        drop = cfg.mamba_dropout
        self.emb_size = D
        self.has_timestamps = bool(cfg.has_timestamps and cfg.use_time_features)
        self.hist_r_drop = float(cfg.mamba_hist_r_drop)

        self.gap_bins = 32
        self.cnt_bins = 15

        # Dedicated pure ID embeddings (completely decoupled from Tower 1 and Tower 2!)
        self.q_emb = nn.Embedding(cfg.num_q, D)
        self.c_emb = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        self.c_emb.weight.data[0].zero_()

        # Strictly pre-response projected clock + completed past burst/break indicators
        clock_dim = 32
        self.pcount_past_emb = nn.Embedding(self.cnt_bins, clock_dim)
        self.pcount_query_emb = nn.Embedding(self.cnt_bins, clock_dim)
        if self.has_timestamps:
            self.sgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.sgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            past_clk_in = 3 * clock_dim + 2  # + past_is_burst + past_is_break (strictly <= s!)
            query_clk_in = 3 * clock_dim
        else:
            past_clk_in = clock_dim
            query_clk_in = clock_dim

        self.past_clock_proj = nn.Sequential(
            nn.Linear(past_clk_in, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(D, D),
        )
        self.query_clock_proj = nn.Sequential(
            nn.Linear(query_clk_in, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(D, D),
        )
        nn.init.zeros_(self.past_clock_proj[-1].weight)
        nn.init.zeros_(self.past_clock_proj[-1].bias)
        nn.init.zeros_(self.query_clock_proj[-1].weight)
        nn.init.zeros_(self.query_clock_proj[-1].bias)

        self.emb_drop = nn.Dropout(drop * 0.5)

        # Dual selective state-space Mamba streams
        self.que_in_proj = nn.Sequential(nn.Linear(4 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5))
        self.kc_in_proj = nn.Sequential(nn.Linear(2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5))
        self.que_blocks = nn.ModuleList(
            [
                CausalMambaBlock(D, d_state=cfg.mamba_d_state, d_conv=cfg.mamba_d_conv, dropout=drop)
                for _ in range(cfg.mamba_layers)
            ]
        )
        self.kc_blocks = nn.ModuleList(
            [
                CausalMambaBlock(D, d_state=cfg.mamba_d_state, d_conv=cfg.mamba_d_conv, dropout=drop)
                for _ in range(cfg.mamba_layers)
            ]
        )
        self.que_out_norm = nn.LayerNorm(D)
        self.kc_out_norm = nn.LayerNorm(D)

        # Calibrated O(B*T*D) 4-head indexed readout
        self.q_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.q_all_w = nn.Embedding(cfg.num_q, D)
        self.q_all_b = nn.Embedding(cfg.num_q, 1)
        nn.init.normal_(self.q_all_w.weight, std=1.0 / math.sqrt(D))
        nn.init.zeros_(self.q_all_b.weight)

        self.c_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.c_all_w = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.c_all_b = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.normal_(self.c_all_w.weight, std=1.0 / math.sqrt(D))
        self.c_all_w.weight.data[0].zero_()
        nn.init.zeros_(self.c_all_b.weight)

        self.c_next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))
        self.q_next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))

        self.branch_names = ["q_all", "c_all", "c_next", "q_next"]
        self.branch_logits = nn.Parameter(torch.tensor([0.5, -0.3, 0.5, 0.3], dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(self, *args, **kwargs) -> None:
        return None

    def set_oof_priors(self, *args, **kwargs) -> None:
        return None

    def _compute_projected_clock(
        self, c: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = valid.shape
        device = valid.device

        c_valid = (c >= 0) & valid.unsqueeze(-1)
        c_safe = c.clamp(0, self.num_c - 1)
        M = torch.zeros((B, L, self.num_c), device=device, dtype=torch.float32)
        M.scatter_add_(-1, c_safe, c_valid.float())
        M = M.clamp_max(1.0)
        kc_num = M.sum(dim=-1).clamp_min(1.0)

        kc_cnt_exc = (_shift_right_cumsum(M) * M).sum(dim=-1) / kc_num
        pcount_bin = torch.round(torch.log2(kc_cnt_exc.double() + 1.0)).long().clamp(0, self.cnt_bins - 1)
        pcount_past_e = self.pcount_past_emb(pcount_bin[:, :-1])
        pcount_query_e = self.pcount_query_emb(pcount_bin[:, 1:])

        if self.has_timestamps:
            tril = torch.ones((L, L), device=device, dtype=torch.bool).tril(-1)
            causal_mask = tril.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
            kc_match_bool = (torch.bmm(M, M.transpose(1, 2)) > 0.5) & causal_mask
            pos = torch.arange(L, device=device).view(1, 1, L)
            last_kc_idx = torch.where(kc_match_bool, pos, -1).amax(dim=-1)
            has_kc_hist = last_kc_idx >= 0
            safe_kc_idx = last_kc_idx.clamp_min(0)
            last_kc_t = t.gather(1, safe_kc_idx)

            prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
            prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid

            # Strictly completed past steps (0..L-2)
            dt_past_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            rgap_past_ms = (t - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_past_bin = _log2_time_bin(dt_past_ms, prev_valid, self.gap_bins)[:, :-1]
            rgap_past_bin = _log2_time_bin(rgap_past_ms, has_kc_hist, self.gap_bins)[:, :-1]
            past_is_burst = ((dt_past_ms == 0) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)
            past_is_break = ((dt_past_ms >= 1_800_000) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)

            # Strictly pre-response query steps (1..L-1, NEVER touches t[target]!)
            clock_hist = prev_t
            t_minus_2 = torch.cat([prev_t[:, :1], prev_t[:, :-1]], dim=1)
            pace_valid = prev_valid & torch.cat([torch.zeros_like(prev_valid[:, :1]), prev_valid[:, :-1]], dim=1)
            prev_pace_ms = (clock_hist - t_minus_2).clamp_min(0) * pace_valid.long()
            clock_proj = clock_hist + torch.where(
                pace_valid, prev_pace_ms.clamp(0, 1_800_000), torch.zeros_like(prev_pace_ms)
            )
            rgap_proj_ms = (clock_proj - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_query_bin = _log2_time_bin(prev_pace_ms, pace_valid, self.gap_bins)[:, 1:]
            rgap_query_bin = _log2_time_bin(rgap_proj_ms, has_kc_hist, self.gap_bins)[:, 1:]

            past_clk_in = torch.cat(
                [
                    self.rgap_past_emb(rgap_past_bin).to(dtype),
                    self.sgap_past_emb(sgap_past_bin).to(dtype),
                    pcount_past_e.to(dtype),
                    past_is_burst,
                    past_is_break,
                ],
                dim=-1,
            )
            query_clk_in = torch.cat(
                [
                    self.rgap_query_emb(rgap_query_bin).to(dtype),
                    self.sgap_query_emb(sgap_query_bin).to(dtype),
                    pcount_query_e.to(dtype),
                ],
                dim=-1,
            )
        else:
            past_clk_in = pcount_past_e.to(dtype)
            query_clk_in = pcount_query_e.to(dtype)

        v_past = valid[:, :-1].to(dtype).unsqueeze(-1)
        v_next = valid[:, 1:].to(dtype).unsqueeze(-1)
        return self.past_clock_proj(past_clk_in) * v_past, self.query_clock_proj(query_clk_in) * v_next

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        r_hist = _apply_causal_hist_r_drop(
            r,
            t,
            valid,
            base_drop=self.hist_r_drop,
            burst_drop=self.cfg.burst_hist_r_drop,
            has_timestamps=self.has_timestamps,
            training=self.training,
        )

        e_q = self.emb_drop(self.q_emb(q))
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        e_c_all = self.c_emb(c_idx)
        e_c = self.emb_drop(
            (e_c_all * c_valid.unsqueeze(-1).to(e_c_all.dtype)).sum(dim=2) / c_cnt.to(e_c_all.dtype)
        )

        clock_past, clock_query = self._compute_projected_clock(c, t, valid, e_q.dtype)
        e_q_past, e_q_next = e_q[:, :-1], e_q[:, 1:]
        e_c_past = e_c[:, :-1] + clock_past
        e_c_next = e_c[:, 1:] + clock_query

        r_past = (r_hist[:, :-1].to(e_q.dtype) * valid[:, :-1].to(e_q.dtype)).unsqueeze(-1)
        one_minus_r = 1.0 - r_past
        v_past_mask = valid[:, :-1].to(e_q.dtype).unsqueeze(-1)

        que_x = self.que_in_proj(
            torch.cat([e_q_past * one_minus_r, e_c_past * one_minus_r, e_q_past * r_past, e_c_past * r_past], dim=-1)
        ) * v_past_mask
        kc_x = self.kc_in_proj(torch.cat([e_c_past * one_minus_r, e_c_past * r_past], dim=-1)) * v_past_mask

        for blk in self.que_blocks:
            que_x = blk(que_x) * v_past_mask
        for blk in self.kc_blocks:
            kc_x = blk(kc_x) * v_past_mask

        h_q = self.que_out_norm(que_x)
        h_c = self.kc_out_norm(kc_x)

        q_next = q[:, 1:]
        u_q_all = self.q_all_mlp(h_q)
        z_q_all = (u_q_all * self.q_all_w(q_next)).sum(dim=-1) + self.q_all_b(q_next).squeeze(-1)

        c_next_idx = c_idx[:, 1:]
        c_next_valid = c_valid[:, 1:]
        c_next_cnt = c_cnt[:, 1:, 0].to(h_c.dtype)
        u_c_all = self.c_all_mlp(h_c)
        c_scores = (u_c_all.unsqueeze(2) * self.c_all_w(c_next_idx)).sum(dim=-1) + self.c_all_b(c_next_idx).squeeze(-1)
        z_c_all = (c_scores * c_next_valid.to(c_scores.dtype)).sum(dim=-1) / c_next_cnt

        qc_next = torch.cat([e_q_next, e_c_next], dim=-1)
        z_c_next = self.c_next_mlp(torch.cat([h_c, qc_next], dim=-1)).squeeze(-1)
        z_q_next = self.q_next_mlp(torch.cat([h_q, qc_next], dim=-1)).squeeze(-1)

        branches = {"q_all": z_q_all, "c_all": z_c_all, "c_next": z_c_next, "q_next": z_q_next}
        stacked = torch.stack([z_q_all, z_c_all, z_c_next, z_q_next], dim=-1)
        w = F.softmax(self.branch_logits, dim=-1)
        logits = self.logit_scale * (w * stacked).sum(dim=-1) + self.logit_bias
        return {"logits": logits, "probs": torch.sigmoid(logits), "branches": branches}


class CausalMonotonicDecayAttention(nn.Module):
    """AKT-inspired Strictly-Causal Monotonic Context-Aware Exponential-Decay Multi-Head Attention."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.25, use_log_step: bool = False):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_log_step = bool(use_log_step)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

        # Per-head strictly positive monotonic decay rate gamma_h = softplus(raw_gamma)
        self.raw_gamma = nn.Parameter(torch.linspace(-2.5, -0.5, num_heads))
        if self.use_log_step:
            self.raw_log_step_decay = nn.Parameter(torch.linspace(-2.5, -1.0, num_heads))
        self.raw_time_decay = nn.Parameter(torch.full((num_heads,), -2.0))
        self.q_match_boost = nn.Parameter(torch.full((num_heads,), 0.4))
        self.kc_match_boost = nn.Parameter(torch.full((num_heads,), 0.2))

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        causal_mask: torch.Tensor,
        log_dt: Optional[torch.Tensor] = None,
        q_match: Optional[torch.Tensor] = None,
        kc_match: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = q_in.shape
        H, hd = self.num_heads, self.head_dim

        Q = self.q_proj(q_in).view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        K = self.k_proj(k_in).view(B, T, H, hd).transpose(1, 2)
        V = self.v_proj(v_in).view(B, T, H, hd).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(hd)  # [B, H, T, T]
        mask_4d = causal_mask.unsqueeze(1)  # [B, 1, T, T]

        # AKT context-aware monotonic distance d(i, j) for j <= i (100% strictly causal!)
        # For row i, raw_a(i, u) is strictly zero for u > i, so exclusive suffix sum over u in [j+1, i] NEVER reads > i!
        raw_scores = scores.masked_fill(~mask_4d, -1e4)
        raw_a = F.softmax(raw_scores, dim=-1) * mask_4d.to(scores.dtype)
        # Exclusive reverse cumsum along key axis within <= i: sum_{u=j+1}^{i} raw_a(i, u)
        rev_cs = torch.cumsum(raw_a.flip(-1), dim=-1).flip(-1) - raw_a
        pos = torch.arange(T, device=q_in.device, dtype=scores.dtype)
        step_dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0.0)  # [T, T]
        ctx_dist = step_dist.view(1, 1, T, T) * rev_cs.clamp_min(0.0)

        gamma = F.softplus(self.raw_gamma).view(1, H, 1, 1).to(scores.dtype)
        scores = scores - gamma * ctx_dist
        if self.use_log_step:
            lsd = F.softplus(self.raw_log_step_decay).view(1, H, 1, 1).to(scores.dtype)
            scores = scores - lsd * torch.log1p(step_dist).view(1, 1, T, T)

        if log_dt is not None:
            td = F.softplus(self.raw_time_decay).view(1, H, 1, 1).to(scores.dtype)
            scores = scores - td * log_dt.unsqueeze(1).to(scores.dtype)
        if q_match is not None:
            scores = scores + self.q_match_boost.view(1, H, 1, 1).to(scores.dtype) * q_match.unsqueeze(1).to(scores.dtype)
        if kc_match is not None:
            scores = scores + self.kc_match_boost.view(1, H, 1, 1).to(scores.dtype) * kc_match.unsqueeze(1).to(scores.dtype)

        scores = scores.masked_fill(~mask_4d, -1e4)
        attn = F.softmax(scores, dim=-1) * mask_4d.to(scores.dtype)
        attn = self.attn_drop(attn)

        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_drop(self.out_proj(ctx))


class ImplicitAKTTower(nn.Module):
    """Pure Implicit Rasch + Causal Monotonic Exponential-Decay Transformer (AKT-style).

    ZERO GRU, ZERO explicit prefix summary stats, ZERO SVD-MIRT, ZERO item-prior shortcuts.
    Provides a genuinely orthogonal pure-Attention sequence inductive bias alongside GRU, Explicit EquiKT, and Mamba.
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        D = cfg.akt_emb
        H = cfg.akt_heads
        drop = cfg.akt_dropout
        self.emb_size = D
        self.has_timestamps = bool(cfg.has_timestamps and cfg.use_time_features)
        self.hist_r_drop = float(cfg.akt_hist_r_drop)
        self.v6_upgrade = bool(cfg.akt_v6_upgrade)

        self.gap_bins = 32
        self.cnt_bins = 15

        # Dedicated pure-ID Rasch embeddings
        self.q_emb = nn.Embedding(cfg.num_q, D)
        self.c_emb = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.q_diff = nn.Embedding(cfg.num_q, 1)
        self.c_var = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        nn.init.zeros_(self.q_diff.weight)
        nn.init.normal_(self.c_var.weight, std=0.02)
        self.c_emb.weight.data[0].zero_()
        self.c_var.weight.data[0].zero_()

        # Multi-KC pure-ID attention pooling
        self.kc_aq = nn.Linear(D, D, bias=False)
        self.kc_ak = nn.Linear(D, D, bias=False)
        self.kc_av = nn.Linear(D, D, bias=False)
        self.kc_norm = nn.LayerNorm(D)
        self.u_norm = nn.LayerNorm(D)
        self.emb_drop = nn.Dropout(drop * 0.5)

        # Strictly pre-response projected clock
        clock_dim = 32
        self.pcount_past_emb = nn.Embedding(self.cnt_bins, clock_dim)
        self.pcount_query_emb = nn.Embedding(self.cnt_bins, clock_dim)
        if self.has_timestamps:
            self.sgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.sgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            past_clk_in = 3 * clock_dim + 2
            query_clk_in = 3 * clock_dim
        else:
            past_clk_in = clock_dim
            query_clk_in = clock_dim

        self.past_clock_proj = nn.Sequential(
            nn.Linear(past_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        self.query_clock_proj = nn.Sequential(
            nn.Linear(query_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        nn.init.zeros_(self.past_clock_proj[-1].weight)
        nn.init.zeros_(self.past_clock_proj[-1].bias)
        nn.init.zeros_(self.query_clock_proj[-1].weight)
        nn.init.zeros_(self.query_clock_proj[-1].bias)

        # History interaction projection (+2 pure-implicit learned IRT surprise dims in v6)
        val_in_dim = 4 * D + (2 if self.v6_upgrade else 0)
        self.val_in_proj = nn.Sequential(nn.Linear(val_in_dim, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5))

        if self.v6_upgrade:
            # True Dual-Encoder AKT-v2: Causal Question-Context Encoder over pure (q, c) ONLY (ZERO r, ZERO t!)
            self.q_ctx_norm1 = nn.LayerNorm(D)
            self.q_ctx_attn = CausalMonotonicDecayAttention(D, H, drop, use_log_step=cfg.akt_use_log_step)
            self.q_ctx_norm2 = nn.LayerNorm(D)
            self.q_ctx_ffn = nn.Sequential(
                nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * D, D), nn.Dropout(drop)
            )
            # Gated global-trajectory residual skip (handles brand-new concepts cleanly!)
            self.global_skip_gate = nn.Linear(3 * D, D)
            nn.init.zeros_(self.global_skip_gate.weight)
            nn.init.constant_(self.global_skip_gate.bias, -1.5)
            # 4th factorized bilinear readout head
            self.bilin_h = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D))
            self.bilin_q = nn.Sequential(nn.Linear(2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))

        # Causal Monotonic-Decay History Self-Attention stack
        self.self_norms1 = nn.ModuleList([nn.LayerNorm(D) for _ in range(cfg.akt_layers)])
        self.self_attns = nn.ModuleList(
            [CausalMonotonicDecayAttention(D, H, drop, use_log_step=cfg.akt_use_log_step) for _ in range(cfg.akt_layers)]
        )
        self.self_norms2 = nn.ModuleList([nn.LayerNorm(D) for _ in range(cfg.akt_layers)])
        self.self_ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * D, D), nn.Dropout(drop))
                for _ in range(cfg.akt_layers)
            ]
        )

        # Causal Monotonic-Decay Target-Query Cross-Attention (retrieves relevant past mastery for target q_{t+1})
        self.cross_q_norm = nn.LayerNorm(D)
        self.cross_k_norm = nn.LayerNorm(D)
        self.cross_v_norm = nn.LayerNorm(D)
        self.cross_attn = CausalMonotonicDecayAttention(D, H, drop, use_log_step=cfg.akt_use_log_step)
        self.cross_ffn_norm = nn.LayerNorm(D)
        self.cross_ffn = nn.Sequential(
            nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * D, D), nn.Dropout(drop)
        )
        self.out_norm = nn.LayerNorm(D)

        # Calibrated 3-head readout (indexed q_all + indexed c_all + next MLP)
        self.q_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.q_all_w = nn.Embedding(cfg.num_q, D)
        self.q_all_b = nn.Embedding(cfg.num_q, 1)
        nn.init.normal_(self.q_all_w.weight, std=1.0 / math.sqrt(D))
        nn.init.zeros_(self.q_all_b.weight)

        self.c_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.c_all_w = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.c_all_b = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.normal_(self.c_all_w.weight, std=1.0 / math.sqrt(D))
        self.c_all_w.weight.data[0].zero_()
        nn.init.zeros_(self.c_all_b.weight)

        self.next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))
        if self.v6_upgrade:
            self.branch_logits = nn.Parameter(torch.tensor([0.3, -0.2, 0.6, 0.4], dtype=torch.float32))
        else:
            self.branch_logits = nn.Parameter(torch.tensor([0.3, -0.2, 0.7], dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(self, *args, **kwargs) -> None:
        return None

    def set_oof_priors(self, *args, **kwargs) -> None:
        return None

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, L = q.shape
        T = L - 1
        device = q.device

        r_hist = _apply_causal_hist_r_drop(
            r,
            t,
            valid,
            base_drop=self.hist_r_drop,
            burst_drop=self.cfg.burst_hist_r_drop,
            has_timestamps=self.has_timestamps,
            training=self.training,
        )

        e_q_raw = self.q_emb(q)
        dtype = e_q_raw.dtype
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        e_c_all = self.c_emb(c_idx)
        e_c_mean = (e_c_all * c_valid.unsqueeze(-1).to(dtype)).sum(dim=2) / c_cnt.to(dtype)

        aq = self.kc_aq(e_q_raw).unsqueeze(2)
        ak = self.kc_ak(e_c_all)
        av = self.kc_av(e_c_all)
        sc = ((aq * ak).sum(dim=-1) / math.sqrt(self.emb_size)).masked_fill(~c_valid, -1e4)
        aw = F.softmax(sc, dim=-1) * c_valid.to(sc.dtype)
        aw = aw / aw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        e_c = self.emb_drop(self.kc_norm(e_c_mean + 0.5 * (aw.unsqueeze(-1) * av).sum(dim=2)))

        v_c = (self.c_var(c_idx) * c_valid.unsqueeze(-1).to(dtype)).sum(dim=2) / c_cnt.to(dtype)
        u_q = self.emb_drop(self.u_norm(e_q_raw + e_c + self.q_diff(q) * v_c))

        # Multi-KC incidence for strictly causal match & projected clock
        c_valid_m = c_valid & valid.unsqueeze(-1)
        c_safe = c.clamp(0, self.num_c - 1)
        M = torch.zeros((B, L, self.num_c), device=device, dtype=torch.float32)
        M.scatter_add_(-1, c_safe, c_valid_m.float())
        M = M.clamp_max(1.0)
        kc_num = M.sum(dim=-1).clamp_min(1.0)

        kc_cnt_exc = (_shift_right_cumsum(M) * M).sum(dim=-1) / kc_num
        pcount_bin = torch.round(torch.log2(kc_cnt_exc.double() + 1.0)).long().clamp(0, self.cnt_bins - 1)
        pcount_past_e = self.pcount_past_emb(pcount_bin[:, :-1])
        pcount_query_e = self.pcount_query_emb(pcount_bin[:, 1:])

        log_dt_self = None
        log_dt_cross = None
        if self.has_timestamps:
            tril_full = torch.ones((L, L), device=device, dtype=torch.bool).tril(-1)
            cm_full = tril_full.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
            kc_match_full = (torch.bmm(M, M.transpose(1, 2)) > 0.5) & cm_full
            pos_l = torch.arange(L, device=device).view(1, 1, L)
            last_kc_idx = torch.where(kc_match_full, pos_l, -1).amax(dim=-1)
            has_kc_hist = last_kc_idx >= 0
            last_kc_t = t.gather(1, last_kc_idx.clamp_min(0))

            prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
            prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid
            dt_past_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            rgap_past_ms = (t - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_past_bin = _log2_time_bin(dt_past_ms, prev_valid, self.gap_bins)[:, :-1]
            rgap_past_bin = _log2_time_bin(rgap_past_ms, has_kc_hist, self.gap_bins)[:, :-1]
            past_is_burst = ((dt_past_ms == 0) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)
            past_is_break = ((dt_past_ms >= 1_800_000) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)

            clock_hist = prev_t
            t_minus_2 = torch.cat([prev_t[:, :1], prev_t[:, :-1]], dim=1)
            pace_valid = prev_valid & torch.cat([torch.zeros_like(prev_valid[:, :1]), prev_valid[:, :-1]], dim=1)
            prev_pace_ms = (clock_hist - t_minus_2).clamp_min(0) * pace_valid.long()
            clock_proj = clock_hist + torch.where(
                pace_valid, prev_pace_ms.clamp(0, 1_800_000), torch.zeros_like(prev_pace_ms)
            )
            rgap_proj_ms = (clock_proj - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_query_bin = _log2_time_bin(prev_pace_ms, pace_valid, self.gap_bins)[:, 1:]
            rgap_query_bin = _log2_time_bin(rgap_proj_ms, has_kc_hist, self.gap_bins)[:, 1:]

            past_clk_in = torch.cat(
                [
                    self.rgap_past_emb(rgap_past_bin).to(dtype),
                    self.sgap_past_emb(sgap_past_bin).to(dtype),
                    pcount_past_e.to(dtype),
                    past_is_burst,
                    past_is_break,
                ],
                dim=-1,
            )
            query_clk_in = torch.cat(
                [
                    self.rgap_query_emb(rgap_query_bin).to(dtype),
                    self.sgap_query_emb(sgap_query_bin).to(dtype),
                    pcount_query_e.to(dtype),
                ],
                dim=-1,
            )
            # Strictly causal pairwise log-minute gaps:
            # Self-attention over past 0..T-1: t_past[i] - t_past[j] for j <= i (NEVER touches t[target]!)
            t_past = t[:, :-1]
            dt_self_min = (t_past.unsqueeze(2) - t_past.unsqueeze(1)).clamp_min(0).float() / 60000.0
            log_dt_self = torch.log1p(dt_self_min)
            # Cross-attention for target i+1: clock_proj[i+1] - t_past[j] for j <= i (NEVER touches t[i+1]!)
            t_proj_next = clock_proj[:, 1:]
            dt_cross_min = (t_proj_next.unsqueeze(2) - t_past.unsqueeze(1)).clamp_min(0).float() / 60000.0
            log_dt_cross = torch.log1p(dt_cross_min)
        else:
            past_clk_in = pcount_past_e.to(dtype)
            query_clk_in = pcount_query_e.to(dtype)

        v_past = valid[:, :-1]
        v_next = valid[:, 1:]
        clock_past = self.past_clock_proj(past_clk_in) * v_past.to(dtype).unsqueeze(-1)
        clock_query = self.query_clock_proj(query_clk_in) * v_next.to(dtype).unsqueeze(-1)

        u_past, u_next = u_q[:, :-1], u_q[:, 1:]
        ec_past = e_c[:, :-1] + clock_past
        ec_next = e_c[:, 1:] + clock_query

        r_past = (r_hist[:, :-1].to(dtype) * v_past.to(dtype)).unsqueeze(-1)
        om_r = 1.0 - r_past
        val_parts = [u_past * om_r, ec_past * om_r, u_past * r_past, ec_past * r_past]
        if self.v6_upgrade:
            # Pure-implicit learned IRT surprise (strictly past q[:, :-1] & r[:, :-1], zero external priors!)
            v_pf = v_past.to(dtype).unsqueeze(-1)
            p_imp_past = torch.sigmoid(self.q_all_b(q[:, :-1]).detach().to(dtype))
            s_imp_past = (r_past - p_imp_past) * v_pf
            f_imp_past = (p_imp_past * (1.0 - p_imp_past)) * v_pf
            val_parts.extend([s_imp_past, f_imp_past])
        h = self.val_in_proj(torch.cat(val_parts, dim=-1)) * v_past.to(dtype).unsqueeze(-1)

        tril_t = torch.ones((T, T), device=device, dtype=torch.bool).tril(0)  # j <= i
        self_mask = tril_t.unsqueeze(0) & v_past.unsqueeze(1) & v_past.unsqueeze(2)
        cross_mask = tril_t.unsqueeze(0) & v_next.unsqueeze(2) & v_past.unsqueeze(1)

        # Exact pure-ID Q-repeat and KC-overlap matrices (zero response/timestamp info!)
        q_past_id, q_next_id = q[:, :-1], q[:, 1:]
        M_past, M_next = M[:, :-1], M[:, 1:]
        q_match_self = (q_past_id.unsqueeze(2) == q_past_id.unsqueeze(1)).float()
        kc_match_self = (torch.bmm(M_past, M_past.transpose(1, 2)) > 0.5).float()
        q_match_cross = (q_next_id.unsqueeze(2) == q_past_id.unsqueeze(1)).float()
        kc_match_cross = (torch.bmm(M_next, M_past.transpose(1, 2)) > 0.5).float()

        for n1, attn, n2, ffn in zip(self.self_norms1, self.self_attns, self.self_norms2, self.self_ffns):
            hn = n1(h)
            h = h + attn(hn, hn, hn, self_mask, log_dt=log_dt_self, q_match=q_match_self, kc_match=kc_match_self)
            h = h + ffn(n2(h))

        if self.v6_upgrade:
            # Causal Question-Context Self-Attention over pure (q, c) ONLY (j <= i, ZERO r, ZERO t!)
            tril_l = torch.ones((L, L), device=device, dtype=torch.bool).tril(0)
            q_ctx_mask = (tril_l.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)) | torch.eye(
                L, device=device, dtype=torch.bool
            ).unsqueeze(0)
            q_match_l = (q.unsqueeze(2) == q.unsqueeze(1)).float()
            kc_match_l = (torch.bmm(M, M.transpose(1, 2)) > 0.5).float()
            uq_n = self.q_ctx_norm1(u_q)
            u_ctx = u_q + self.q_ctx_attn(uq_n, uq_n, uq_n, q_ctx_mask, log_dt=None, q_match=q_match_l, kc_match=kc_match_l)
            u_ctx = u_ctx + self.q_ctx_ffn(self.q_ctx_norm2(u_ctx))
            q_query = u_ctx[:, 1:] + clock_query
            k_hist = u_ctx[:, :-1] + clock_past
        else:
            q_query = u_next + clock_query
            k_hist = u_past + clock_past

        h_cross = self.cross_attn(
            self.cross_q_norm(q_query),
            self.cross_k_norm(k_hist),
            self.cross_v_norm(h),
            cross_mask,
            log_dt=log_dt_cross,
            q_match=q_match_cross,
            kc_match=kc_match_cross,
        )
        if self.v6_upgrade:
            g_skip = torch.sigmoid(self.global_skip_gate(torch.cat([h_cross, h, u_next], dim=-1)))
            h_comb = h_cross + g_skip * h
            h_out = self.out_norm(h_comb + self.cross_ffn(self.cross_ffn_norm(h_comb)))
        else:
            h_out = self.out_norm(h_cross + self.cross_ffn(self.cross_ffn_norm(h_cross)))

        # Calibrated 3-head (v4/v5) or 4-head (v6) readout
        u_q_all = self.q_all_mlp(h_out)
        z_q_all = (u_q_all * self.q_all_w(q_next_id)).sum(dim=-1) + self.q_all_b(q_next_id).squeeze(-1)

        c_next_idx = c_idx[:, 1:]
        c_next_valid = c_valid[:, 1:]
        c_next_cnt = c_cnt[:, 1:, 0].to(dtype)
        u_c_all = self.c_all_mlp(h_out)
        c_scores = (u_c_all.unsqueeze(2) * self.c_all_w(c_next_idx)).sum(dim=-1) + self.c_all_b(c_next_idx).squeeze(-1)
        z_c_all = (c_scores * c_next_valid.to(c_scores.dtype)).sum(dim=-1) / c_next_cnt

        z_next = self.next_mlp(torch.cat([h_out, u_next, ec_next], dim=-1)).squeeze(-1)

        if self.v6_upgrade:
            z_bilin = (
                self.bilin_h(h_out) * self.bilin_q(torch.cat([u_next, ec_next], dim=-1))
            ).sum(dim=-1) / math.sqrt(self.emb_size) + self.q_diff(q_next_id).squeeze(-1)
            branches = {"q_all": z_q_all, "c_all": z_c_all, "next": z_next, "bilin": z_bilin}
            stacked = torch.stack([z_q_all, z_c_all, z_next, z_bilin], dim=-1)
        else:
            branches = {"q_all": z_q_all, "c_all": z_c_all, "next": z_next}
            stacked = torch.stack([z_q_all, z_c_all, z_next], dim=-1)
        w = F.softmax(self.branch_logits, dim=-1)
        logits = self.logit_scale * (w * stacked).sum(dim=-1) + self.logit_bias
        return {"logits": logits, "probs": torch.sigmoid(logits), "branches": branches}


class CausalGatedDilatedTCNBlock(nn.Module):
    """Strictly-Causal Left-Padded Depthwise-Separable Dilated Conv + GLU Gating (BIBO-stable FIR filter)."""

    def __init__(self, d_model: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.30):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, dilation=dilation, groups=d_model, padding=0
        )
        self.pw_glu = nn.Linear(d_model, 2 * d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = F.pad(h, (self.pad, 0))       # STRICT left padding ONLY (0 on right!)
        h = self.dw_conv(h).transpose(1, 2)
        val, gate = self.pw_glu(h).chunk(2, dim=-1)
        out = self.pw_out(self.drop(val * torch.sigmoid(gate)))
        return x + self.drop(out)


class ImplicitTCNTower(nn.Module):
    """5th Orthogonal Sequence Family: Pure Implicit Multi-Scale Causal Gated Dilated TCN.

    Dilations [1, 2, 4, 8, 16] (receptive field = 63 steps): bounded-variance FIR temporal filtering
    with ZERO recurrent state blowup, ZERO prefix summary stats, and ZERO item-prior shortcuts.
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        D = cfg.tcn_emb
        drop = cfg.tcn_dropout
        self.emb_size = D
        self.has_timestamps = bool(cfg.has_timestamps and cfg.use_time_features)
        self.hist_r_drop = float(cfg.tcn_hist_r_drop)
        self.gap_bins = 32
        self.cnt_bins = 15

        self.q_emb = nn.Embedding(cfg.num_q, D)
        self.c_emb = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        self.c_emb.weight.data[0].zero_()

        clock_dim = 32
        self.pcount_past_emb = nn.Embedding(self.cnt_bins, clock_dim)
        self.pcount_query_emb = nn.Embedding(self.cnt_bins, clock_dim)
        if self.has_timestamps:
            self.sgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.sgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            past_clk_in = 3 * clock_dim + 2
            query_clk_in = 3 * clock_dim
        else:
            past_clk_in = clock_dim
            query_clk_in = clock_dim

        self.past_clock_proj = nn.Sequential(
            nn.Linear(past_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        self.query_clock_proj = nn.Sequential(
            nn.Linear(query_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        nn.init.zeros_(self.past_clock_proj[-1].weight)
        nn.init.zeros_(self.past_clock_proj[-1].bias)
        nn.init.zeros_(self.query_clock_proj[-1].weight)
        nn.init.zeros_(self.query_clock_proj[-1].bias)

        self.emb_drop = nn.Dropout(drop * 0.5)
        self.que_in_proj = nn.Sequential(nn.Linear(4 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5))
        self.kc_in_proj = nn.Sequential(nn.Linear(2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5))

        dilations = [1, 2, 4, 8, 16]
        self.que_blocks = nn.ModuleList(
            [CausalGatedDilatedTCNBlock(D, kernel_size=3, dilation=dl, dropout=drop) for dl in dilations]
        )
        self.kc_blocks = nn.ModuleList(
            [CausalGatedDilatedTCNBlock(D, kernel_size=3, dilation=dl, dropout=drop) for dl in dilations]
        )
        self.que_out_norm = nn.LayerNorm(D)
        self.kc_out_norm = nn.LayerNorm(D)

        self.q_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.q_all_w = nn.Embedding(cfg.num_q, D)
        self.q_all_b = nn.Embedding(cfg.num_q, 1)
        nn.init.normal_(self.q_all_w.weight, std=1.0 / math.sqrt(D))
        nn.init.zeros_(self.q_all_b.weight)

        self.c_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.c_all_w = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.c_all_b = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.normal_(self.c_all_w.weight, std=1.0 / math.sqrt(D))
        self.c_all_w.weight.data[0].zero_()
        nn.init.zeros_(self.c_all_b.weight)

        self.c_next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))
        self.q_next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))

        self.branch_names = ["q_all", "c_all", "c_next", "q_next"]
        self.branch_logits = nn.Parameter(torch.tensor([0.5, -0.3, 0.5, 0.3], dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(self, *args, **kwargs) -> None:
        return None

    def set_oof_priors(self, *args, **kwargs) -> None:
        return None

    def _compute_projected_clock(
        self, c: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = valid.shape
        device = valid.device
        c_valid = (c >= 0) & valid.unsqueeze(-1)
        c_safe = c.clamp(0, self.num_c - 1)
        M = torch.zeros((B, L, self.num_c), device=device, dtype=torch.float32)
        M.scatter_add_(-1, c_safe, c_valid.float())
        M = M.clamp_max(1.0)
        kc_num = M.sum(dim=-1).clamp_min(1.0)
        kc_cnt_exc = (_shift_right_cumsum(M) * M).sum(dim=-1) / kc_num
        pcount_bin = torch.round(torch.log2(kc_cnt_exc.double() + 1.0)).long().clamp(0, self.cnt_bins - 1)
        pcount_past_e = self.pcount_past_emb(pcount_bin[:, :-1])
        pcount_query_e = self.pcount_query_emb(pcount_bin[:, 1:])

        if self.has_timestamps:
            tril = torch.ones((L, L), device=device, dtype=torch.bool).tril(-1)
            causal_mask = tril.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
            kc_match_bool = (torch.bmm(M, M.transpose(1, 2)) > 0.5) & causal_mask
            pos = torch.arange(L, device=device).view(1, 1, L)
            last_kc_idx = torch.where(kc_match_bool, pos, -1).amax(dim=-1)
            has_kc_hist = last_kc_idx >= 0
            last_kc_t = t.gather(1, last_kc_idx.clamp_min(0))

            prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
            prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid
            dt_past_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            rgap_past_ms = (t - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_past_bin = _log2_time_bin(dt_past_ms, prev_valid, self.gap_bins)[:, :-1]
            rgap_past_bin = _log2_time_bin(rgap_past_ms, has_kc_hist, self.gap_bins)[:, :-1]
            past_is_burst = ((dt_past_ms == 0) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)
            past_is_break = ((dt_past_ms >= 1_800_000) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)

            clock_hist = prev_t
            t_minus_2 = torch.cat([prev_t[:, :1], prev_t[:, :-1]], dim=1)
            pace_valid = prev_valid & torch.cat([torch.zeros_like(prev_valid[:, :1]), prev_valid[:, :-1]], dim=1)
            prev_pace_ms = (clock_hist - t_minus_2).clamp_min(0) * pace_valid.long()
            clock_proj = clock_hist + torch.where(
                pace_valid, prev_pace_ms.clamp(0, 1_800_000), torch.zeros_like(prev_pace_ms)
            )
            rgap_proj_ms = (clock_proj - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_query_bin = _log2_time_bin(prev_pace_ms, pace_valid, self.gap_bins)[:, 1:]
            rgap_query_bin = _log2_time_bin(rgap_proj_ms, has_kc_hist, self.gap_bins)[:, 1:]

            past_clk_in = torch.cat(
                [
                    self.rgap_past_emb(rgap_past_bin).to(dtype),
                    self.sgap_past_emb(sgap_past_bin).to(dtype),
                    pcount_past_e.to(dtype),
                    past_is_burst,
                    past_is_break,
                ],
                dim=-1,
            )
            query_clk_in = torch.cat(
                [
                    self.rgap_query_emb(rgap_query_bin).to(dtype),
                    self.sgap_query_emb(sgap_query_bin).to(dtype),
                    pcount_query_e.to(dtype),
                ],
                dim=-1,
            )
        else:
            past_clk_in = pcount_past_e.to(dtype)
            query_clk_in = pcount_query_e.to(dtype)

        v_past = valid[:, :-1].to(dtype).unsqueeze(-1)
        v_next = valid[:, 1:].to(dtype).unsqueeze(-1)
        return self.past_clock_proj(past_clk_in) * v_past, self.query_clock_proj(query_clk_in) * v_next

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        r_hist = _apply_causal_hist_r_drop(
            r,
            t,
            valid,
            base_drop=self.hist_r_drop,
            burst_drop=self.cfg.burst_hist_r_drop,
            has_timestamps=self.has_timestamps,
            training=self.training,
        )
        e_q = self.emb_drop(self.q_emb(q))
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        e_c_all = self.c_emb(c_idx)
        e_c = self.emb_drop((e_c_all * c_valid.unsqueeze(-1).to(e_c_all.dtype)).sum(dim=2) / c_cnt.to(e_c_all.dtype))

        clock_past, clock_query = self._compute_projected_clock(c, t, valid, e_q.dtype)
        e_q_past, e_q_next = e_q[:, :-1], e_q[:, 1:]
        e_c_past = e_c[:, :-1] + clock_past
        e_c_next = e_c[:, 1:] + clock_query

        r_past = (r_hist[:, :-1].to(e_q.dtype) * valid[:, :-1].to(e_q.dtype)).unsqueeze(-1)
        om_r = 1.0 - r_past
        v_past_mask = valid[:, :-1].to(e_q.dtype).unsqueeze(-1)

        que_x = self.que_in_proj(
            torch.cat([e_q_past * om_r, e_c_past * om_r, e_q_past * r_past, e_c_past * r_past], dim=-1)
        ) * v_past_mask
        kc_x = self.kc_in_proj(torch.cat([e_c_past * om_r, e_c_past * r_past], dim=-1)) * v_past_mask

        for blk in self.que_blocks:
            que_x = blk(que_x) * v_past_mask
        for blk in self.kc_blocks:
            kc_x = blk(kc_x) * v_past_mask

        h_q = self.que_out_norm(que_x)
        h_c = self.kc_out_norm(kc_x)

        q_next = q[:, 1:]
        u_q_all = self.q_all_mlp(h_q)
        z_q_all = (u_q_all * self.q_all_w(q_next)).sum(dim=-1) + self.q_all_b(q_next).squeeze(-1)

        c_next_idx = c_idx[:, 1:]
        c_next_valid = c_valid[:, 1:]
        c_next_cnt = c_cnt[:, 1:, 0].to(h_c.dtype)
        u_c_all = self.c_all_mlp(h_c)
        c_scores = (u_c_all.unsqueeze(2) * self.c_all_w(c_next_idx)).sum(dim=-1) + self.c_all_b(c_next_idx).squeeze(-1)
        z_c_all = (c_scores * c_next_valid.to(c_scores.dtype)).sum(dim=-1) / c_next_cnt

        qc_next = torch.cat([e_q_next, e_c_next], dim=-1)
        z_c_next = self.c_next_mlp(torch.cat([h_c, qc_next], dim=-1)).squeeze(-1)
        z_q_next = self.q_next_mlp(torch.cat([h_q, qc_next], dim=-1)).squeeze(-1)

        branches = {"q_all": z_q_all, "c_all": z_c_all, "c_next": z_c_next, "q_next": z_q_next}
        stacked = torch.stack([z_q_all, z_c_all, z_c_next, z_q_next], dim=-1)
        w = F.softmax(self.branch_logits, dim=-1)
        logits = self.logit_scale * (w * stacked).sum(dim=-1) + self.logit_bias
        return {"logits": logits, "probs": torch.sigmoid(logits), "branches": branches}


class ImplicitSlotMemoryTower(nn.Module):
    """5th Truly Orthogonal Sequence Family: Vectorized Associative Concept-Slot Key-Value Memory (DKVMN/GLA).

    Maintains M latent concept memory slots V_t in R^{M x d_v} with content-based softmax addressing
    and strictly-causal per-slot erase-and-add linear recurrence:
        V_{t, m} = alpha_{t, m} * V_{t-1, m} + w_{t, m} * a_t,   alpha_{t, m} in [0.5, 1.0].
    Uses exact parallel log-decay matmul for T <= 256 (0.3ms, zero overflow!) and exact recurrent
    evaluation for T > 256 (tiny memory on L=2000+ full sequences).
    ZERO GRU, ZERO Softmax history attention, ZERO external item priors, ZERO gradient leakage.
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        D = cfg.slot_emb
        M = cfg.slot_num_slots
        dv = max(16, D // 8)
        drop = cfg.slot_dropout
        self.emb_size = D
        self.num_slots = M
        self.slot_dim = dv
        self.has_timestamps = bool(cfg.has_timestamps and cfg.use_time_features)
        self.hist_r_drop = float(cfg.slot_hist_r_drop)
        self.gap_bins = 32
        self.cnt_bins = 15

        # Dedicated pure-ID Rasch + multi-KC attention embeddings
        self.q_emb = nn.Embedding(cfg.num_q, D)
        self.c_emb = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.q_diff = nn.Embedding(cfg.num_q, 1)
        self.c_var = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        nn.init.zeros_(self.q_diff.weight)
        nn.init.normal_(self.c_var.weight, std=0.02)
        self.c_emb.weight.data[0].zero_()
        self.c_var.weight.data[0].zero_()

        self.kc_aq = nn.Linear(D, D, bias=False)
        self.kc_ak = nn.Linear(D, D, bias=False)
        self.kc_av = nn.Linear(D, D, bias=False)
        self.kc_norm = nn.LayerNorm(D)
        self.u_norm = nn.LayerNorm(D)
        self.emb_drop = nn.Dropout(drop * 0.5)

        # Strictly pre-response projected clock
        clock_dim = 32
        self.pcount_past_emb = nn.Embedding(self.cnt_bins, clock_dim)
        self.pcount_query_emb = nn.Embedding(self.cnt_bins, clock_dim)
        if self.has_timestamps:
            self.sgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.sgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            past_clk_in = 3 * clock_dim + 2
            query_clk_in = 3 * clock_dim
        else:
            past_clk_in = clock_dim
            query_clk_in = clock_dim

        self.past_clock_proj = nn.Sequential(
            nn.Linear(past_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        self.query_clock_proj = nn.Sequential(
            nn.Linear(query_clk_in, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(D, D)
        )
        nn.init.zeros_(self.past_clock_proj[-1].weight)
        nn.init.zeros_(self.past_clock_proj[-1].bias)
        nn.init.zeros_(self.query_clock_proj[-1].weight)
        nn.init.zeros_(self.query_clock_proj[-1].bias)

        # Associative Concept-Slot Key-Value Memory parameters
        self.key_proj = nn.Linear(D, D, bias=False)
        self.slot_keys = nn.Parameter(torch.randn(M, D) * (1.0 / math.sqrt(D)))
        self.slot_init = nn.Parameter(torch.zeros(1, M, dv))

        # Write stream (pure-implicit past interaction -> add vector & per-slot erase gate, zero in-sample item-bias shortcut)
        self.write_in = nn.Sequential(
            nn.Linear(4 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop * 0.5)
        )
        self.add_proj = nn.Sequential(nn.Linear(D, dv), nn.Tanh())
        self.erase_proj = nn.Linear(D, M)
        nn.init.zeros_(self.erase_proj.weight)
        nn.init.constant_(self.erase_proj.bias, -1.0)

        # Readout projection combining slot-addressed mastery, global mean slot state, and target context
        self.read_out_proj = nn.Sequential(
            nn.Linear(2 * dv + 2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D), nn.LayerNorm(D)
        )

        # Calibrated 4-head readout (indexed q_all + indexed c_all + bilinear + next MLP)
        self.q_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.q_all_w = nn.Embedding(cfg.num_q, D)
        self.q_all_b = nn.Embedding(cfg.num_q, 1)
        nn.init.normal_(self.q_all_w.weight, std=1.0 / math.sqrt(D))
        nn.init.zeros_(self.q_all_b.weight)

        self.c_all_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.Dropout(drop))
        self.c_all_w = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.c_all_b = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.normal_(self.c_all_w.weight, std=1.0 / math.sqrt(D))
        self.c_all_w.weight.data[0].zero_()
        nn.init.zeros_(self.c_all_b.weight)

        self.bilin_h = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D))
        self.bilin_q = nn.Sequential(nn.Linear(2 * D, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))
        self.next_mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * D, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, 1))

        self.branch_logits = nn.Parameter(torch.tensor([0.3, -0.2, 0.5, 0.5], dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(self, *args, **kwargs) -> None:
        return None

    def set_oof_priors(self, *args, **kwargs) -> None:
        return None

    def _compute_projected_clock(
        self, c: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = valid.shape
        device = valid.device
        c_valid = (c >= 0) & valid.unsqueeze(-1)
        c_safe = c.clamp(0, self.num_c - 1)
        M_inc = torch.zeros((B, L, self.num_c), device=device, dtype=torch.float32)
        M_inc.scatter_add_(-1, c_safe, c_valid.float())
        M_inc = M_inc.clamp_max(1.0)
        kc_num = M_inc.sum(dim=-1).clamp_min(1.0)
        kc_cnt_exc = (_shift_right_cumsum(M_inc) * M_inc).sum(dim=-1) / kc_num
        pcount_bin = torch.round(torch.log2(kc_cnt_exc.double() + 1.0)).long().clamp(0, self.cnt_bins - 1)
        pcount_past_e = self.pcount_past_emb(pcount_bin[:, :-1])
        pcount_query_e = self.pcount_query_emb(pcount_bin[:, 1:])

        if self.has_timestamps:
            tril = torch.ones((L, L), device=device, dtype=torch.bool).tril(-1)
            causal_mask = tril.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
            kc_match_bool = (torch.bmm(M_inc, M_inc.transpose(1, 2)) > 0.5) & causal_mask
            pos = torch.arange(L, device=device).view(1, 1, L)
            last_kc_idx = torch.where(kc_match_bool, pos, -1).amax(dim=-1)
            has_kc_hist = last_kc_idx >= 0
            last_kc_t = t.gather(1, last_kc_idx.clamp_min(0))

            prev_t = torch.cat([t[:, :1], t[:, :-1]], dim=1)
            prev_valid = torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1) & valid
            dt_past_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            rgap_past_ms = (t - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_past_bin = _log2_time_bin(dt_past_ms, prev_valid, self.gap_bins)[:, :-1]
            rgap_past_bin = _log2_time_bin(rgap_past_ms, has_kc_hist, self.gap_bins)[:, :-1]
            past_is_burst = ((dt_past_ms == 0) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)
            past_is_break = ((dt_past_ms >= 1_800_000) & prev_valid).to(dtype)[:, :-1].unsqueeze(-1)

            clock_hist = prev_t
            t_minus_2 = torch.cat([prev_t[:, :1], prev_t[:, :-1]], dim=1)
            pace_valid = prev_valid & torch.cat([torch.zeros_like(prev_valid[:, :1]), prev_valid[:, :-1]], dim=1)
            prev_pace_ms = (clock_hist - t_minus_2).clamp_min(0) * pace_valid.long()
            clock_proj = clock_hist + torch.where(
                pace_valid, prev_pace_ms.clamp(0, 1_800_000), torch.zeros_like(prev_pace_ms)
            )
            rgap_proj_ms = (clock_proj - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_query_bin = _log2_time_bin(prev_pace_ms, pace_valid, self.gap_bins)[:, 1:]
            rgap_query_bin = _log2_time_bin(rgap_proj_ms, has_kc_hist, self.gap_bins)[:, 1:]

            past_clk_in = torch.cat(
                [
                    self.rgap_past_emb(rgap_past_bin).to(dtype),
                    self.sgap_past_emb(sgap_past_bin).to(dtype),
                    pcount_past_e.to(dtype),
                    past_is_burst,
                    past_is_break,
                ],
                dim=-1,
            )
            query_clk_in = torch.cat(
                [
                    self.rgap_query_emb(rgap_query_bin).to(dtype),
                    self.sgap_query_emb(sgap_query_bin).to(dtype),
                    pcount_query_e.to(dtype),
                ],
                dim=-1,
            )
        else:
            past_clk_in = pcount_past_e.to(dtype)
            query_clk_in = pcount_query_e.to(dtype)

        v_past = valid[:, :-1].to(dtype).unsqueeze(-1)
        v_next = valid[:, 1:].to(dtype).unsqueeze(-1)
        return self.past_clock_proj(past_clk_in) * v_past, self.query_clock_proj(query_clk_in) * v_next

    def _run_slot_recurrence(
        self,
        w_past: torch.Tensor,
        w_next: torch.Tensor,
        alpha: torch.Tensor,
        add_v: torch.Tensor,
        v_past_f: torch.Tensor,
        force_recurrent: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact causal slot recurrence returning (read_vec [B,T,dv], mean_vec [B,T,dv])."""
        B, T, M = w_past.shape
        dv = add_v.shape[-1]
        dtype = add_v.dtype
        write_w = w_past * v_past_f  # [B, T, M]

        if T <= 256 and not force_recurrent:
            log_a = torch.log(alpha.float())  # [B, T, M], <= 0
            L_cs = torch.cumsum(log_a, dim=1)  # [B, T, M], monotonically <= 0
            # diff[b, i, j, m] = L_cs[b, i, m] - L_cs[b, j, m] <= 0 for j <= i (ZERO overflow!)
            diff = (L_cs.unsqueeze(2) - L_cs.unsqueeze(1)).clamp_max(0.0).permute(0, 3, 1, 2)  # [B, M, T, T]
            tril = torch.ones((T, T), device=w_past.device, dtype=torch.bool).tril(0)
            K_dec = torch.where(tril.view(1, 1, T, T), torch.exp(diff), torch.zeros_like(diff))  # [B, M, T, T]
            U = write_w.float().transpose(1, 2).unsqueeze(-1) * add_v.float().unsqueeze(1)  # [B, M, T, dv]
            V_past = torch.matmul(K_dec, U)  # [B, M, T, dv]
            V_init = torch.exp(L_cs.transpose(1, 2)).unsqueeze(-1) * self.slot_init.float().unsqueeze(2)
            V_all = V_past + V_init  # [B, M, T, dv]
            read_vec = torch.einsum("btm,bmtd->btd", w_next.float(), V_all).to(dtype)
            mean_vec = V_all.mean(dim=1).to(dtype)
            return read_vec, mean_vec

        # Exact memory-lean sequential recurrence for T > 256 (e.g. L=2000 full-sequence eval)
        state = self.slot_init.float().expand(B, M, dv).clone()
        a_f = alpha.float()
        ww_f = write_w.float()
        add_f = add_v.float()
        wn_f = w_next.float()
        reads, means = [], []
        for i in range(T):
            state = a_f[:, i].unsqueeze(-1) * state + ww_f[:, i].unsqueeze(-1) * add_f[:, i].unsqueeze(1)
            reads.append((wn_f[:, i].unsqueeze(-1) * state).sum(dim=1))
            means.append(state.mean(dim=1))
        return torch.stack(reads, dim=1).to(dtype), torch.stack(means, dim=1).to(dtype)

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        r_hist = _apply_causal_hist_r_drop(
            r,
            t,
            valid,
            base_drop=self.hist_r_drop,
            burst_drop=self.cfg.burst_hist_r_drop,
            has_timestamps=self.has_timestamps,
            training=self.training,
        )
        e_q_raw = self.q_emb(q)
        dtype = e_q_raw.dtype
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        e_c_all = self.c_emb(c_idx)
        e_c_mean = (e_c_all * c_valid.unsqueeze(-1).to(dtype)).sum(dim=2) / c_cnt.to(dtype)

        aq = self.kc_aq(e_q_raw).unsqueeze(2)
        ak = self.kc_ak(e_c_all)
        av = self.kc_av(e_c_all)
        sc = ((aq * ak).sum(dim=-1) / math.sqrt(self.emb_size)).masked_fill(~c_valid, -1e4)
        aw = F.softmax(sc, dim=-1) * c_valid.to(sc.dtype)
        aw = aw / aw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        e_c = self.emb_drop(self.kc_norm(e_c_mean + 0.5 * (aw.unsqueeze(-1) * av).sum(dim=2)))

        v_c = (self.c_var(c_idx) * c_valid.unsqueeze(-1).to(dtype)).sum(dim=2) / c_cnt.to(dtype)
        u_q = self.emb_drop(self.u_norm(e_q_raw + e_c + self.q_diff(q) * v_c))

        # Content-based slot addressing over pure (q, c) ONLY (zero r, zero t!)
        slot_logits = torch.matmul(self.key_proj(u_q), self.slot_keys.to(dtype).transpose(0, 1)) / math.sqrt(self.emb_size)
        w_all = F.softmax(slot_logits, dim=-1)  # [B, L, M]
        w_past, w_next = w_all[:, :-1], w_all[:, 1:]

        clock_past, clock_query = self._compute_projected_clock(c, t, valid, dtype)
        u_past, u_next = u_q[:, :-1], u_q[:, 1:]
        ec_past = e_c[:, :-1] + clock_past
        ec_next = e_c[:, 1:] + clock_query

        v_past_f = valid[:, :-1].to(dtype).unsqueeze(-1)
        r_past = (r_hist[:, :-1].to(dtype) * valid[:, :-1].to(dtype)).unsqueeze(-1)
        om_r = 1.0 - r_past

        x_past = self.write_in(
            torch.cat([u_past * om_r, ec_past * om_r, u_past * r_past, ec_past * r_past], dim=-1)
        ) * v_past_f
        add_v = self.add_proj(x_past) * v_past_f  # [B, T, dv]
        erase_g = torch.sigmoid(self.erase_proj(x_past))  # [B, T, M]
        alpha = (1.0 - 0.5 * w_past * erase_g * v_past_f).clamp(0.5, 1.0)  # [B, T, M]

        read_vec, mean_vec = self._run_slot_recurrence(w_past, w_next, alpha, add_v, v_past_f)
        h_out = self.read_out_proj(torch.cat([read_vec, mean_vec, u_next, ec_next], dim=-1))

        # Calibrated 4-head readout
        q_next_id = q[:, 1:]
        u_q_all = self.q_all_mlp(h_out)
        z_q_all = (u_q_all * self.q_all_w(q_next_id)).sum(dim=-1) + self.q_all_b(q_next_id).squeeze(-1)

        c_next_idx = c_idx[:, 1:]
        c_next_valid = c_valid[:, 1:]
        c_next_cnt = c_cnt[:, 1:, 0].to(dtype)
        u_c_all = self.c_all_mlp(h_out)
        c_scores = (u_c_all.unsqueeze(2) * self.c_all_w(c_next_idx)).sum(dim=-1) + self.c_all_b(c_next_idx).squeeze(-1)
        z_c_all = (c_scores * c_next_valid.to(c_scores.dtype)).sum(dim=-1) / c_next_cnt

        z_bilin = (
            self.bilin_h(h_out) * self.bilin_q(torch.cat([u_next, ec_next], dim=-1))
        ).sum(dim=-1) / math.sqrt(self.emb_size) + self.q_diff(q_next_id).squeeze(-1)
        z_next = self.next_mlp(torch.cat([h_out, u_next, ec_next], dim=-1)).squeeze(-1)

        branches = {"q_all": z_q_all, "c_all": z_c_all, "bilin": z_bilin, "next": z_next}
        stacked = torch.stack([z_q_all, z_c_all, z_bilin, z_next], dim=-1)
        w = F.softmax(self.branch_logits, dim=-1)
        logits = self.logit_scale * (w * stacked).sum(dim=-1) + self.logit_bias
        return {"logits": logits, "probs": torch.sigmoid(logits), "branches": branches}


class VolatilityShrinkageFusionHead(nn.Module):
    """Stop-Grad Multi-Tower Gate + End-to-End Strictly-Causal Dynamic-Volatility Shrinkage."""

    def __init__(
        self,
        num_towers: int,
        vol_dim: int = 9,
        use_vol_shrink: bool = True,
        vol_shrink_max: float = 0.25,
        ema_decay: float = 0.90,
        gate_tau: float = 0.85,
        no_raw_z: bool = False,
        use_fixed_fusion: bool = False,
        tower_weights: Optional[List[float]] = None,
        vol_shrink_fixed: float = 0.0,
        vol_shrink_burst: float = 0.0,
        vol_shrink_epist: float = 0.0,
        freeze_fusion_cal: bool = False,
    ):
        super().__init__()
        self.num_towers = num_towers
        self.use_vol_shrink = use_vol_shrink
        self.vol_shrink_max = float(vol_shrink_max)
        self.ema_decay = float(ema_decay)
        self.gate_tau = float(gate_tau)
        self.no_raw_z = bool(no_raw_z)
        self.use_fixed_fusion = bool(use_fixed_fusion)
        self.vol_shrink_fixed = float(vol_shrink_fixed)
        self.vol_shrink_burst = float(vol_shrink_burst)
        self.vol_shrink_epist = float(vol_shrink_epist)
        self.freeze_fusion_cal = bool(freeze_fusion_cal)
        self.use_analytical_shrink = (
            self.vol_shrink_fixed > 0.0 or self.vol_shrink_burst > 0.0 or self.vol_shrink_epist > 0.0
        )

        if tower_weights is not None and len(tower_weights) == num_towers:
            tw = torch.tensor(tower_weights, dtype=torch.float32)
            tw = tw / tw.sum().clamp_min(1e-6)
        else:
            tw = torch.full((num_towers,), 1.0 / float(num_towers), dtype=torch.float32)
        self.register_buffer("prior_weights", tw, persistent=False)

        if not self.use_fixed_fusion:
            # Inputs: [optional Z (M), z_std (1), z_range (1), vol_ctx (9)]
            in_dim = (0 if self.no_raw_z else num_towers) + 2 + vol_dim
            self.gate_mlp = nn.Sequential(
                nn.Linear(in_dim, 48),
                nn.LayerNorm(48),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(48, num_towers),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)

        if use_vol_shrink and not self.use_analytical_shrink:
            self.shrink_mlp = nn.Sequential(
                nn.Linear(2 + vol_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.shrink_mlp[-1].weight)
            nn.init.constant_(self.shrink_mlp[-1].bias, -2.5)  # start gently near ~0.02

        self.fusion_scale = nn.Parameter(torch.ones(1), requires_grad=(not self.freeze_fusion_cal))
        self.fusion_bias = nn.Parameter(torch.zeros(1), requires_grad=(not self.freeze_fusion_cal))

    def forward(
        self,
        tower_logits: List[torch.Tensor],
        vol_ctx: torch.Tensor,
        b_stat: torch.Tensor,
        valid_next: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # STRICT STOP-GRAD on all tower logits, context, and static item difficulty anchor!
        Z = torch.stack([z.detach() for z in tower_logits], dim=-1)  # [B, T, M]
        dtype = Z.dtype
        z_std = Z.std(dim=-1, unbiased=False, keepdim=True)  # [B, T, 1]
        z_range = (Z.max(dim=-1, keepdim=True).values - Z.min(dim=-1, keepdim=True).values)
        vc = vol_ctx.detach().to(dtype)

        if self.use_fixed_fusion:
            weights = self.prior_weights.to(dtype).view(1, 1, -1).expand_as(Z)
        else:
            gate_in = torch.cat([z_std, z_range, vc], dim=-1) if self.no_raw_z else torch.cat([Z, z_std, z_range, vc], dim=-1)
            raw_gate = self.gate_mlp(gate_in)
            log_prior = torch.log(self.prior_weights.to(dtype).clamp_min(1e-4)).view(1, 1, -1)
            weights = F.softmax(log_prior + self.gate_tau * torch.tanh(raw_gate), dim=-1)  # [B, T, M]
        z_mix = (weights * Z).sum(dim=-1)  # [B, T]

        if self.use_vol_shrink:
            B, T = z_mix.shape
            device = z_mix.device
            bs = b_stat.detach().to(dtype)
            z_dyn = z_mix - bs  # [B, T]

            # Strictly causal exclusive EMA over strictly earlier target positions s < t!
            pos = torch.arange(T, device=device)
            dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(1)  # [T, T]
            strict_tril = torch.ones((T, T), device=device, dtype=torch.bool).tril(-1)
            decay_mat = (self.ema_decay ** (dist - 1).float()).to(dtype) * strict_tril.to(dtype)
            vn = valid_next.to(dtype)
            w_ema = decay_mat.unsqueeze(0) * vn.unsqueeze(1) * vn.unsqueeze(2)  # [B, T, T]
            w_sum = w_ema.sum(dim=-1)  # [B, T]
            z_dyn_ema = torch.bmm(w_ema, z_dyn.unsqueeze(-1)).squeeze(-1) / (w_sum + 1.0)

            if self.use_analytical_shrink:
                gamma_raw = torch.full_like(z_mix, self.vol_shrink_fixed)
                if self.vol_shrink_burst > 0.0:
                    # vc[..., 1] is strictly pre-response causal burst_rate_10 (< target t)
                    gamma_raw = gamma_raw + self.vol_shrink_burst * vc[..., 1].clamp(0.0, 1.0)
                if self.vol_shrink_epist > 0.0:
                    # z_std is cross-tower epistemic disagreement across orthogonal sequence families
                    gamma_raw = gamma_raw + self.vol_shrink_epist * torch.tanh(z_std.squeeze(-1) / 0.5)
                gamma = gamma_raw.clamp(0.0, self.vol_shrink_max) * (w_sum > 1e-6).to(dtype)
            else:
                shrink_in = torch.cat([z_std, z_range, vc], dim=-1)
                gamma = self.vol_shrink_max * torch.sigmoid(self.shrink_mlp(shrink_in).squeeze(-1))
                gamma = gamma * (w_sum > 1e-6).to(dtype)  # step 0 untouched
            z_out = bs + (1.0 - gamma) * z_dyn + gamma * z_dyn_ema
        else:
            gamma = torch.zeros_like(z_mix)
            z_out = z_mix

        logits = self.fusion_scale * z_out + self.fusion_bias
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "weights": weights,
            "gamma": gamma,
            "avg_uniform": Z.mean(dim=-1),
        }


class EquiKTv4(nn.Module):
    """Decoupled Multi-Tower KT supporting:
      - `equikt_v3_p2`:   Dual-Tower (Implicit GRU + Explicit OOF-EquiKT)
      - `equikt_v4`:      Tri-Tower (Implicit GRU + Explicit OOF-EquiKT + Tower 3 in {"mamba", "akt", "nosvd_attn"})
      - `equikt_v4_quad`: Quad-Tower (Implicit GRU + Explicit OOF-EquiKT + Implicit AKT Transformer + Implicit Mamba SSM)
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.is_tri = cfg.arch_mode == "equikt_v4"
        self.is_quad = cfg.arch_mode in ("equikt_v4_quad", "equikt_v6_quad_slot")
        self.is_penta = cfg.arch_mode in ("equikt_v5_penta", "equikt_v6_penta_slot")

        # Tower 1: Pure Implicit Dual-GRU + Projected Clock
        self.tower1 = ImplicitRecurrentTower(cfg)

        # Tower 2: Explicit Structural + Q-C Graph + (OOF) SVD-MIRT + Session + Causal Forgetting Attention
        t2_cfg = EquiKTConfig(**cfg.to_dict())
        t2_cfg.arch_mode = "equikt"
        self.tower2 = EquiKT(t2_cfg)

        # Optional Tower 3, Tower 4, Tower 5
        self.tower3: Optional[nn.Module] = None
        self.tower4: Optional[nn.Module] = None
        self.tower5: Optional[nn.Module] = None
        if cfg.arch_mode == "equikt_v5_penta":
            self.tower3 = ImplicitAKTTower(cfg)
            self.tower4 = ImplicitMambaTower(cfg)
            self.tower5 = ImplicitTCNTower(cfg)
        elif cfg.arch_mode == "equikt_v6_penta_slot":
            self.tower3 = ImplicitAKTTower(cfg)
            self.tower4 = ImplicitMambaTower(cfg)
            self.tower5 = ImplicitSlotMemoryTower(cfg)
        elif cfg.arch_mode == "equikt_v6_quad_slot":
            self.tower3 = ImplicitAKTTower(cfg)
            self.tower4 = ImplicitSlotMemoryTower(cfg)
        elif cfg.arch_mode == "equikt_v4_quad":
            self.tower3 = ImplicitAKTTower(cfg)
            self.tower4 = ImplicitMambaTower(cfg)
        elif self.is_tri:
            if cfg.tri_t3_mode == "mamba":
                self.tower3 = ImplicitMambaTower(cfg)
            elif cfg.tri_t3_mode == "akt":
                self.tower3 = ImplicitAKTTower(cfg)
            elif cfg.tri_t3_mode == "tcn":
                self.tower3 = ImplicitTCNTower(cfg)
            elif cfg.tri_t3_mode == "slot":
                self.tower3 = ImplicitSlotMemoryTower(cfg)
            elif cfg.tri_t3_mode == "nosvd_attn":
                t3_cfg = EquiKTConfig(**cfg.to_dict())
                t3_cfg.arch_mode = "equikt"
                t3_cfg.use_svd_mirt = False
                t3_cfg.use_qc_graph = False
                t3_cfg.use_gru_branch = False
                self.tower3 = EquiKT(t3_cfg)
            else:
                raise ValueError(f"Unknown tri_t3_mode: {cfg.tri_t3_mode}")

        num_towers = 5 if self.is_penta else (4 if self.is_quad else (3 if self.is_tri else 2))
        tw_list = None
        if cfg.fusion_tower_weights.strip():
            tw_list = [float(x.strip()) for x in cfg.fusion_tower_weights.split(",") if x.strip()]
        self.fusion = VolatilityShrinkageFusionHead(
            num_towers=num_towers,
            vol_dim=9,
            use_vol_shrink=cfg.use_vol_shrink,
            vol_shrink_max=cfg.vol_shrink_max,
            ema_decay=cfg.vol_shrink_ema,
            gate_tau=cfg.fusion_gate_tau,
            no_raw_z=cfg.fusion_no_raw_z,
            use_fixed_fusion=cfg.use_fixed_fusion,
            tower_weights=tw_list,
            vol_shrink_fixed=cfg.vol_shrink_fixed,
            vol_shrink_burst=cfg.vol_shrink_burst,
            vol_shrink_epist=cfg.vol_shrink_epist,
            freeze_fusion_cal=cfg.freeze_fusion_cal,
        )

    def set_structural_priors(
        self,
        q_logit: np.ndarray,
        q_log_cnt: np.ndarray,
        svd_item_vec: Optional[np.ndarray] = None,
        qc_rows: Optional[np.ndarray] = None,
        qc_cols: Optional[np.ndarray] = None,
    ) -> None:
        self.tower2.set_structural_priors(q_logit, q_log_cnt, svd_item_vec, qc_rows, qc_cols)
        if self.tower3 is not None:
            self.tower3.set_structural_priors(q_logit, q_log_cnt, svd_item_vec, qc_rows, qc_cols)
        if self.tower4 is not None:
            self.tower4.set_structural_priors(q_logit, q_log_cnt, svd_item_vec, qc_rows, qc_cols)

    def set_oof_priors(self, oof_q_logit: np.ndarray, oof_svd_item_vec: np.ndarray) -> None:
        self.tower2.set_oof_priors(oof_q_logit, oof_svd_item_vec)
        if self.tower3 is not None and hasattr(self.tower3, "set_oof_priors"):
            self.tower3.set_oof_priors(oof_q_logit, oof_svd_item_vec)
        if self.tower4 is not None and hasattr(self.tower4, "set_oof_priors"):
            self.tower4.set_oof_priors(oof_q_logit, oof_svd_item_vec)

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        oof_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        out1 = self.tower1(q, c, r, t, valid)
        out2 = self.tower2(q, c, r, t, valid, oof_idx=oof_idx)
        tower_logits = [out1["logits"], out2["logits"]]
        branches = {"tower1": out1["logits"], "tower2": out2["logits"]}

        out3 = None
        if self.tower3 is not None:
            if isinstance(self.tower3, EquiKT):
                out3 = self.tower3(q, c, r, t, valid, oof_idx=oof_idx)
            else:
                out3 = self.tower3(q, c, r, t, valid)
            tower_logits.append(out3["logits"])
            branches["tower3"] = out3["logits"]

        out4 = None
        if self.tower4 is not None:
            out4 = self.tower4(q, c, r, t, valid)
            tower_logits.append(out4["logits"])
            branches["tower4"] = out4["logits"]

        out5 = None
        if self.tower5 is not None:
            out5 = self.tower5(q, c, r, t, valid)
            tower_logits.append(out5["logits"])
            branches["tower5"] = out5["logits"]

        f_out = self.fusion(tower_logits, out2["vol_ctx"], out2["b_stat"], valid[:, 1:])
        branches["avg_uniform"] = f_out["avg_uniform"]

        res: Dict[str, Any] = {
            "logits": f_out["logits"],
            "probs": f_out["probs"],
            "weights": f_out["weights"],
            "gamma": f_out["gamma"],
            "tower1": out1,
            "tower2": out2,
            "branches": branches,
        }
        if out3 is not None:
            res["tower3"] = out3
        if out4 is not None:
            res["tower4"] = out4
        if out5 is not None:
            res["tower5"] = out5
        return res


def _smooth_within_seq_rank_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    margin_scale: float = 1.0,
    tail_alpha: float = 0.0,
) -> torch.Tensor:
    pos_mask = mask & (targets > 0.5)
    neg_mask = mask & (targets <= 0.5)
    pair_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
    pair_cnt = pair_mask.to(logits.dtype).sum(dim=(1, 2))
    has_pairs = pair_cnt > 0
    if not has_pairs.any():
        return logits.new_zeros(())
    diff = (logits.unsqueeze(1) - logits.unsqueeze(2)) * margin_scale
    pair_loss = F.softplus(diff) * pair_mask.to(logits.dtype)
    per_seq = pair_loss.sum(dim=(1, 2))[has_pairs] / pair_cnt[has_pairs]
    if tail_alpha > 0.0 and per_seq.numel() > 1:
        rel = per_seq.detach() - per_seq.detach().mean()
        w = (1.0 + tail_alpha * rel).clamp(0.7, 1.5)
        w = w / w.mean()
        return (w * per_seq).mean()
    return per_seq.mean()


def _bernoulli_forward_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask_f: torch.Tensor,
    temp: float = 1.0,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact Bernoulli forward KL(sigmoid(z_t/T) || sigmoid(z_s/T)) * T^2 with stop-grad teacher."""
    T = float(temp)
    zt = teacher_logits.detach().float() / T
    zs = student_logits.float() / T
    pt = torch.sigmoid(zt)
    ce = F.binary_cross_entropy_with_logits(zs, pt, reduction="none")
    ent = -(pt * torch.log(pt.clamp_min(1e-7)) + (1.0 - pt) * torch.log((1.0 - pt).clamp_min(1e-7)))
    kl = (ce - ent).clamp_min(0.0) * (T * T)
    w = mask_f.float() if weights is None else (mask_f.float() * weights.detach().float())
    return (kl * w).sum() / mask_f.float().sum().clamp_min(1.0)


def _compute_implicit_tower_loss(
    out_t: Dict[str, Any],
    targets: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    w_pos: torch.Tensor,
    denom_all: torch.Tensor,
    cfg: EquiKTConfig,
    teacher_z: Optional[torch.Tensor] = None,
    kd_mask_f: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equitable loss for implicit towers (T1 GRU, T3 AKT, T4 Mamba): supports student-balanced BCE,
    within-sequence pairwise ranking, optional tail emphasis, and strictly isolated OOF-KD."""
    z = out_t["logits"]
    elem = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    t_pooled = (elem * w_pos).sum() / denom_all

    sb_w = float(cfg.all_tower_seq_bce)
    if sb_w > 0.0:
        seq_cnt = w_pos.sum(dim=1)
        valid_seq = seq_cnt > 0
        t_seq = ((elem * w_pos).sum(dim=1)[valid_seq] / seq_cnt[valid_seq]).mean() if valid_seq.any() else t_pooled
        t_main = (1.0 - sb_w) * t_pooled + sb_w * t_seq
    else:
        t_main = t_pooled

    if cfg.kd_alpha > 0.0 and teacher_z is not None and kd_mask_f is not None and kd_mask_f.sum() > 0:
        t_kd = _bernoulli_forward_kl(z, teacher_z, kd_mask_f, temp=cfg.kd_temp)
        t_main = (1.0 - float(cfg.kd_alpha)) * t_main + float(cfg.kd_alpha) * t_kd.to(t_main.dtype)

    t_rank = (
        _smooth_within_seq_rank_loss(z, targets, mask, cfg.rank_margin_scale, cfg.all_tower_tail_alpha)
        if cfg.all_tower_rank > 0.0
        else z.new_zeros(())
    )
    t_aux = torch.stack(
        [
            (F.binary_cross_entropy_with_logits(bz, y, reduction="none") * w_pos).sum() / denom_all
            for bz in out_t["branches"].values()
        ]
    ).mean()
    loss_t = t_main + float(cfg.all_tower_rank) * t_rank + 0.25 * t_aux
    return loss_t, t_pooled


def compute_equikt_v4_loss(
    outputs: Dict[str, Any],
    targets: torch.Tensor,
    smask: torch.Tensor,
    cfg: EquiKTConfig,
    epoch: int = 1,
    teacher_z: Optional[torch.Tensor] = None,
    kd_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Strictly gradient-isolated multi-tower loss + equitable ranking + optional LOTO & OOF-KD."""
    mask = smask.bool()
    mask_f = mask.to(outputs["logits"].dtype)
    w_pos = _build_position_weights(mask_f, cfg.pos_weight_alpha)
    denom_all = w_pos.sum().clamp_min(1.0)
    denom_unw = mask_f.sum().clamp_min(1.0)
    y = targets.to(outputs["logits"].dtype)

    kd_mask_f = (
        (mask & kd_mask.bool()).to(outputs["logits"].dtype)
        if (cfg.kd_alpha > 0.0 and teacher_z is not None and kd_mask is not None)
        else None
    )

    # 1) Tower 1 (Implicit GRU)
    loss_t1, t1_bce = _compute_implicit_tower_loss(
        outputs["tower1"], targets, y, mask, w_pos, denom_all, cfg, teacher_z=teacher_z, kd_mask_f=kd_mask_f
    )

    # 2) Tower 2 (Explicit EquiKT): full EquiKT v2 objective + optional OOF-KD
    l2_dict = compute_equikt_loss(outputs["tower2"], targets, smask, cfg)
    loss_t2 = l2_dict["total"]
    if kd_mask_f is not None and kd_mask_f.sum() > 0:
        t2_kd = _bernoulli_forward_kl(outputs["tower2"]["logits"], teacher_z, kd_mask_f, temp=cfg.kd_temp)
        # Blend soft OOF-KD cleanly with Tower 2's main BCE while preserving rank + aux
        loss_t2 = (1.0 - float(cfg.kd_alpha)) * loss_t2 + float(cfg.kd_alpha) * (
            t2_kd.to(loss_t2.dtype)
            + cfg.rank_loss_weight * l2_dict["rank"].to(loss_t2.dtype)
            + cfg.aux_weight * l2_dict["aux"].to(loss_t2.dtype)
        )

    # 3) Optional Tower 3, Tower 4, & Tower 5
    loss_t3 = outputs["logits"].new_zeros(())
    if "tower3" in outputs:
        out3 = outputs["tower3"]
        if cfg.arch_mode in ("equikt_v4_quad", "equikt_v5_penta") or cfg.tri_t3_mode in ("mamba", "akt", "tcn"):
            loss_t3, _ = _compute_implicit_tower_loss(
                out3, targets, y, mask, w_pos, denom_all, cfg, teacher_z=teacher_z, kd_mask_f=kd_mask_f
            )
        else:
            loss_t3 = compute_equikt_loss(out3, targets, smask, cfg)["total"]

    loss_t4 = outputs["logits"].new_zeros(())
    if "tower4" in outputs:
        loss_t4, _ = _compute_implicit_tower_loss(
            outputs["tower4"], targets, y, mask, w_pos, denom_all, cfg, teacher_z=teacher_z, kd_mask_f=kd_mask_f
        )

    loss_t5 = outputs["logits"].new_zeros(())
    if "tower5" in outputs:
        loss_t5, _ = _compute_implicit_tower_loss(
            outputs["tower5"], targets, y, mask, w_pos, denom_all, cfg, teacher_z=teacher_z, kd_mask_f=kd_mask_f
        )

    # 3b) Optional Confidence-Gated Leave-One-Tower-Out (LOTO) Outlier Suppression (exact 0.0 cross-tower grad!)
    loss_loto = outputs["logits"].new_zeros(())
    if cfg.loto_weight > 0.0 and epoch > cfg.loto_warmup_epochs:
        ramp = min(1.0, float(epoch - cfg.loto_warmup_epochs) / 6.0)
        eff_loto_w = float(cfg.loto_weight) * ramp
        tower_logits = [outputs["tower1"]["logits"], outputs["tower2"]["logits"]]
        if "tower3" in outputs:
            tower_logits.append(outputs["tower3"]["logits"])
        if "tower4" in outputs:
            tower_logits.append(outputs["tower4"]["logits"])
        if "tower5" in outputs:
            tower_logits.append(outputs["tower5"]["logits"])
        M_t = len(tower_logits)
        tau2 = max(1e-4, float(cfg.loto_tau) ** 2)
        loto_terms = []
        for m_idx in range(M_t):
            others = torch.stack([tower_logits[j].detach() for j in range(M_t) if j != m_idx], dim=-1)
            mu_other = others.mean(dim=-1)
            var_other = others.var(dim=-1, unbiased=False)
            conf = torch.exp(-var_other.float() / tau2)
            loto_terms.append(_bernoulli_forward_kl(tower_logits[m_idx], mu_other, mask_f, temp=1.0, weights=conf))
        loss_loto = eff_loto_w * torch.stack(loto_terms).sum().to(outputs["logits"].dtype)

    # 4) Stop-grad Fusion Head: calibrated pooled + seq-balanced BCE + fusion-level smooth pairwise ranking!
    z_f = outputs["logits"]
    elem_f = F.binary_cross_entropy_with_logits(z_f, y, reduction="none")
    f_pooled = (elem_f * w_pos).sum() / denom_all

    seq_cnt = w_pos.sum(dim=1)
    valid_seq = seq_cnt > 0
    if valid_seq.any():
        f_seq = ((elem_f * w_pos).sum(dim=1)[valid_seq] / seq_cnt[valid_seq]).mean()
    else:
        f_seq = f_pooled
    f_seq_w = min(0.20, cfg.seq_bce_weight)
    loss_f_main = (1.0 - f_seq_w) * f_pooled + f_seq_w * f_seq

    f_rank = (
        _smooth_within_seq_rank_loss(z_f, targets, mask, cfg.rank_margin_scale)
        if cfg.fuse_rank_weight > 0.0
        else z_f.new_zeros(())
    )

    # Gentle prior regularization toward target prior weights + optional batch-mean balance anchor
    weights = outputs["weights"]  # [B, T, M]
    M = weights.shape[-1]
    if cfg.fusion_tower_weights.strip():
        tw = [float(x.strip()) for x in cfg.fusion_tower_weights.split(",") if x.strip()]
        target_p = torch.tensor(tw, device=weights.device, dtype=weights.dtype)
        target_p = target_p / target_p.sum().clamp_min(1e-6)
    else:
        target_p = torch.full((M,), 1.0 / float(M), device=weights.device, dtype=weights.dtype)
    prior_reg = (((weights - target_p.view(1, 1, M)) ** 2).mean(dim=-1) * mask_f).sum() / denom_unw
    mean_anchor_reg = weights.new_zeros(())
    if cfg.fusion_mean_anchor > 0.0:
        w_mean = (weights * mask_f.unsqueeze(-1)).sum(dim=(0, 1)) / denom_unw
        mean_anchor_reg = ((w_mean - target_p) ** 2).sum()
    loss_fuse = (
        loss_f_main
        + float(cfg.fuse_rank_weight) * f_rank
        + float(cfg.fusion_prior_weight) * prior_reg
        + float(cfg.fusion_mean_anchor) * mean_anchor_reg
    )

    total = loss_t1 + loss_t2 + loss_t3 + loss_t4 + loss_t5 + loss_loto + loss_fuse
    return {
        "total": total,
        "bce_pooled": f_pooled.detach(),
        "bce_seq": f_seq.detach(),
        "rank": f_rank.detach(),
        "aux": (0.5 * (t1_bce + l2_dict["bce_pooled"])).detach(),
        "loss_t1": loss_t1.detach(),
        "loss_t2": loss_t2.detach(),
        "loss_t3": loss_t3.detach(),
        "loss_t4": loss_t4.detach(),
        "loss_t5": loss_t5.detach(),
        "loss_loto": loss_loto.detach(),
        "loss_fuse": loss_fuse.detach(),
        "gamma_mean": ((outputs["gamma"] * mask_f).sum() / denom_unw).detach(),
    }


def _bernoulli_sym_kl(z_a: torch.Tensor, z_b: torch.Tensor, mask_f: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """Exact symmetric Bernoulli KL: 0.5 * (KL(pa||pb) + KL(pb||pa)) = 0.5 * (sigmoid(za) - sigmoid(zb)) * (za - zb)."""
    za = z_a.float()
    zb = z_b.float()
    kl = 0.5 * (torch.sigmoid(za) - torch.sigmoid(zb)) * (za - zb)
    return (kl * mask_f.float()).sum() / denom.float()


def compute_isolated_rdrop_loss(
    outs_a: Dict[str, Any],
    outs_b: Dict[str, Any],
    smask: torch.Tensor,
) -> torch.Tensor:
    """Strictly gradient-isolated R-Drop symmetric KL across all towers + fusion head (zero cross-tower leakage)."""
    mask_f = smask.bool().to(outs_a["logits"].dtype)
    denom = mask_f.sum().clamp_min(1.0)
    if "tower1" in outs_a and "tower2" in outs_a:
        kl = _bernoulli_sym_kl(outs_a["tower1"]["logits"], outs_b["tower1"]["logits"], mask_f, denom)
        kl = kl + _bernoulli_sym_kl(outs_a["tower2"]["logits"], outs_b["tower2"]["logits"], mask_f, denom)
        if "tower3" in outs_a:
            kl = kl + _bernoulli_sym_kl(outs_a["tower3"]["logits"], outs_b["tower3"]["logits"], mask_f, denom)
        if "tower4" in outs_a:
            kl = kl + _bernoulli_sym_kl(outs_a["tower4"]["logits"], outs_b["tower4"]["logits"], mask_f, denom)
        if "tower5" in outs_a:
            kl = kl + _bernoulli_sym_kl(outs_a["tower5"]["logits"], outs_b["tower5"]["logits"], mask_f, denom)
        kl = kl + _bernoulli_sym_kl(outs_a["logits"], outs_b["logits"], mask_f, denom)
        return kl
    return _bernoulli_sym_kl(outs_a["logits"], outs_b["logits"], mask_f, denom)
