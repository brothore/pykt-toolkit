"""EquiKT v3: Decoupled Implicit-Explicit Dual-Tower Knowledge Tracing.

Built from our first-principles forensic discovery on student-level AUC variance:
  - Explicit structural / attentive / SVD-MIRT / session models (EquiKT v2) achieve strong
    overall/macro AUC and dramatic range compression on session-shifting & rare-item students,
    but their shared explicit summary-stat shortcuts slightly increase within-student logit
    volatility on noisy / high-switch / rapid-guessing students (inflating Var(Delta)).
  - Pure implicit dual-GRU models with strictly pre-response projected clock (zero prefix
    summary stats) learn a genuinely orthogonal representation (student-AUC corr ~0.96)
    with ultra-smooth, low-variance logits, but suffer from QIKT's uncalibrated 3x logit sum
    bug (BCE 0.568) and lack Q-C graph, SVD-MIRT, and session/forgetting attention.
  - Simply coupling them in one shared network causes gradient shortcutting (the fast explicit
    branch starves the implicit GRU, driving correlation to 0.995 and erasing the variance gain).

EquiKT v3 resolves this in a SINGLE standalone, 100% strictly-causal model via:
  1. Tower 1 (`ImplicitRecurrentTower`): gradient-isolated pure implicit dual-GRU (`que_gru` on
     [q, c+clock, r], `kc_gru` on [c+clock, r]) with memory-efficient O(B*T*H) indexed full-rank
     question/concept readouts (`q_all`, `c_all`, `c_next`, `q_next`) and calibrated convex fusion.
     Zero prefix summary stats, zero item-prior shortcuts, pure calibrated BCE objective.
  2. Tower 2 (`EquiKT` v2): gradient-isolated explicit structural + Q-C bipartite graph +
     train-only SVD-MIRT + within-session context + causal self/forgetting cross-attention.
  3. Stop-Grad Volatility-Aware Calibrated Fusion Head: combines `z1.detach()` and `z2.detach()`
     through a softly bounded convex gate alpha_t in [0.5 - delta, 0.5 + delta] conditioned on
     strictly causal volatility & support cues (`stu_switch_rate`, `burst_rate`, `hist_n`,
     `kc_cnt`, `mirt_support`, `sess_len`, `q_cnt`, `p_item_prior`).
     Stop-grad strictly preserves mathematical gradient isolation between the two towers!

Strict pre-response causality guarantee:
  At target position t (predicting r_t), ONLY (q_<=t, c_<=t, r_<t, t_<t) enter any computation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pykt.models.equikt import (
    EquiKT,
    EquiKTConfig,
    _apply_causal_hist_r_drop,
    _build_position_weights,
    _causal_ema_inclusive,
    _shift_right_cumsum,
    compute_equikt_loss,
)


def _log2_time_bin(dt_ms: torch.Tensor, mask: torch.Tensor, num_bins: int) -> torch.Tensor:
    """Strictly causal log2-minute bucketing with 0 reserved for invalid/missing gaps."""
    raw = torch.round(torch.log2(dt_ms.double() / 60000.0 + 1.0)).long() + 1
    return torch.where(mask, raw.clamp(1, num_bins - 1), torch.zeros_like(dt_ms))


class ImplicitRecurrentTower(nn.Module):
    """Tower 1: Pure Implicit Dual-GRU + Strictly Pre-Response Projected Clock + Calibrated 4-Head Readout.

    ZERO explicit prefix accuracy / MIRT / session summary statistics.
    Uses O(B*T*H) indexed question/concept embedding dot products instead of dense Linear(H, num_q)
    so it is mathematically identical to QIKT's `out_question_all` / `out_concept_all` while scaling
    effortlessly to Q=7,652 (Peiyou) and Q=17,737 (ASSIST2009).
    """

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_q = cfg.num_q
        self.num_c = cfg.num_c
        D = cfg.tower1_emb
        drop = cfg.tower1_dropout
        self.emb_size = D
        self.has_timestamps = bool(cfg.has_timestamps and cfg.use_time_features)
        self.hist_r_drop = float(cfg.tower1_hist_r_drop)
        self.use_kc_attn = bool(cfg.tower1_use_kc_attn or cfg.t1_v6_upgrade)
        self.use_burst_tokens = bool(cfg.tower1_burst_tokens)
        self.num_layers = int(cfg.tower1_layers)
        self.v6_upgrade = bool(cfg.t1_v6_upgrade)

        self.gap_bins = 32
        self.cnt_bins = 15

        # Dedicated pure ID embeddings (no static item-prior bias shortcut!)
        self.q_emb = nn.Embedding(cfg.num_q, D)
        self.c_emb = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        nn.init.normal_(self.q_emb.weight, std=0.04)
        nn.init.normal_(self.c_emb.weight, std=0.04)
        self.c_emb.weight.data[0].zero_()

        if self.use_kc_attn:
            self.kc_attn_q = nn.Linear(D, D, bias=False)
            self.kc_attn_k = nn.Linear(D, D, bias=False)
            self.kc_attn_v = nn.Linear(D, D, bias=False)
            self.kc_attn_norm = nn.LayerNorm(D)

        if self.v6_upgrade:
            # Pure-implicit Rasch question difficulty variation (zero external priors!)
            self.q_diff = nn.Embedding(cfg.num_q, 1)
            self.c_var = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
            nn.init.zeros_(self.q_diff.weight)
            nn.init.normal_(self.c_var.weight, std=0.02)
            self.c_var.weight.data[0].zero_()
            self.u_norm = nn.LayerNorm(D)
            # Dual-timescale slow-EMA residual fusion gates (zero-init for smooth residual start)
            self.slow_q_gate = nn.Linear(2 * D, D)
            self.slow_c_gate = nn.Linear(2 * D, D)
            nn.init.zeros_(self.slow_q_gate.weight)
            nn.init.constant_(self.slow_q_gate.bias, -2.0)
            nn.init.zeros_(self.slow_c_gate.weight)
            nn.init.constant_(self.slow_c_gate.bias, -2.0)

        # Strictly pre-response projected clock embeddings (same clean parameterization for past & query)
        clock_dim = 32
        self.pcount_past_emb = nn.Embedding(self.cnt_bins, clock_dim)
        self.pcount_query_emb = nn.Embedding(self.cnt_bins, clock_dim)
        if self.has_timestamps:
            self.sgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_past_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.sgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            self.rgap_query_emb = nn.Embedding(self.gap_bins, clock_dim)
            past_clock_in = 3 * clock_dim + (2 if self.use_burst_tokens else 0)
            query_clock_in = 3 * clock_dim
        else:
            past_clock_in = clock_dim
            query_clock_in = clock_dim

        self.past_clock_proj = nn.Sequential(
            nn.Linear(past_clock_in, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(D, D),
        )
        self.query_clock_proj = nn.Sequential(
            nn.Linear(query_clock_in, D),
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
        self.gru_drop = nn.Dropout(drop)

        # Dual specialized GRUs:
        #   - que_gru sees [e_q, e_c_clock] x (1-r, r) (+ optional pure-implicit IRT surprise)
        #   - kc_gru  sees [e_c_clock]      x (1-r, r) (+ optional pure-implicit IRT surprise)
        surp_extra = 2 if self.v6_upgrade else 0
        self.que_gru = nn.GRU(4 * D + surp_extra, D, batch_first=True)
        self.kc_gru = nn.GRU(2 * D + surp_extra, D, batch_first=True)
        if self.num_layers >= 2:
            self.que_res_norm = nn.LayerNorm(D)
            self.que_gru2 = nn.GRU(D, D, batch_first=True)
            self.kc_res_norm = nn.LayerNorm(D)
            self.kc_gru2 = nn.GRU(D, D, batch_first=True)

        # 1) Indexed full-rank question_all readout: exact equivalent of MLP(h_q) -> Linear(D, num_q)
        self.q_all_mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(D, D),
            nn.ReLU(),
            nn.Dropout(drop),
        )
        self.q_all_w = nn.Embedding(cfg.num_q, D)
        self.q_all_b = nn.Embedding(cfg.num_q, 1)
        nn.init.normal_(self.q_all_w.weight, std=1.0 / math.sqrt(D))
        nn.init.zeros_(self.q_all_b.weight)

        # 2) Indexed full-rank concept_all readout: exact equivalent of MLP(h_c) -> Linear(D, num_c)
        self.c_all_mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(D, D),
            nn.ReLU(),
            nn.Dropout(drop),
        )
        self.c_all_w = nn.Embedding(cfg.num_c + 1, D, padding_idx=0)
        self.c_all_b = nn.Embedding(cfg.num_c + 1, 1, padding_idx=0)
        nn.init.normal_(self.c_all_w.weight, std=1.0 / math.sqrt(D))
        self.c_all_w.weight.data[0].zero_()
        nn.init.zeros_(self.c_all_b.weight)

        # 3) Concept-next readout: MLP([h_c, e_q_next, e_c_next_clock]) -> 1
        self.c_next_mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(3 * D, D),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )

        # 4) Question-next readout (repaired from QIKT's dead head!): MLP([h_q, e_q_next, e_c_next_clock]) -> 1
        self.q_next_mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(3 * D, D),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(D, 1),
        )

        # Learned calibrated convex combination (eliminates QIKT's 3x uncalibrated logit sum bug!)
        self.branch_names = ["q_all", "c_all", "c_next", "q_next"]
        self.branch_logits = nn.Parameter(torch.tensor([0.5, -0.3, 0.5, 0.3], dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(self, *args, **kwargs) -> None:
        # Pure implicit tower deliberately uses ZERO external item priors / SVD / graph shortcuts!
        return None

    def _compute_projected_clock(
        self,
        c: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal past (0..L-2) and pre-response query (1..L-1) clock deltas."""
        B, L = valid.shape
        device = valid.device

        # Multi-KC incidence for strictly exclusive past KC counts & last KC occurrence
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

            # 1) Completed past steps (0..L-2): uses ONLY t[0..s] for step s!
            dt_past_ms = (t - prev_t).clamp_min(0) * prev_valid.long()
            rgap_past_ms = (t - last_kc_t).clamp_min(0) * has_kc_hist.long()
            sgap_past_bin = _log2_time_bin(dt_past_ms, prev_valid, self.gap_bins)[:, :-1]
            rgap_past_bin = _log2_time_bin(rgap_past_ms, has_kc_hist, self.gap_bins)[:, :-1]

            # 2) Pre-response query steps (1..L-1): uses ONLY t[< target], NEVER t[target]!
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

            past_parts = [self.rgap_past_emb(rgap_past_bin), self.sgap_past_emb(sgap_past_bin), pcount_past_e]
            if self.use_burst_tokens:
                past_is_burst = ((dt_past_ms == 0) & prev_valid).to(pcount_past_e.dtype)[:, :-1].unsqueeze(-1)
                past_is_break = ((dt_past_ms >= 1_800_000) & prev_valid).to(pcount_past_e.dtype)[:, :-1].unsqueeze(-1)
                past_parts.extend([past_is_burst, past_is_break])
            past_clk_in = torch.cat(past_parts, dim=-1)
            query_clk_in = torch.cat(
                [self.rgap_query_emb(rgap_query_bin), self.sgap_query_emb(sgap_query_bin), pcount_query_e], dim=-1
            )
        else:
            past_clk_in = pcount_past_e
            query_clk_in = pcount_query_e

        v_past = valid[:, :-1].to(dtype).unsqueeze(-1)
        v_next = valid[:, 1:].to(dtype).unsqueeze(-1)
        clock_past = self.past_clock_proj(past_clk_in.to(dtype)) * v_past
        clock_query = self.query_clock_proj(query_clk_in.to(dtype)) * v_next
        return clock_past, clock_query

    def forward(
        self,
        q: torch.Tensor,
        c: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        valid: torch.Tensor,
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

        e_q_raw = self.q_emb(q)  # [B, L, D]
        e_q = self.emb_drop(e_q_raw)
        c_idx = (c + 1).clamp(0, self.num_c)
        c_valid = c >= 0
        c_cnt = c_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        e_c_all = self.c_emb(c_idx)
        e_c_mean = (e_c_all * c_valid.unsqueeze(-1).to(e_c_all.dtype)).sum(dim=2) / c_cnt.to(e_c_all.dtype)
        if self.use_kc_attn:
            aq = self.kc_attn_q(e_q_raw).unsqueeze(2)
            ak = self.kc_attn_k(e_c_all)
            av = self.kc_attn_v(e_c_all)
            sc = (aq * ak).sum(dim=-1) / math.sqrt(self.emb_size)
            sc = sc.masked_fill(~c_valid, -1e4)
            aw = F.softmax(sc, dim=-1) * c_valid.to(sc.dtype)
            aw = aw / aw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            e_c_att = (aw.unsqueeze(-1) * av).sum(dim=2)
            e_c = self.emb_drop(self.kc_attn_norm(e_c_mean + 0.5 * e_c_att))
        else:
            e_c = self.emb_drop(e_c_mean)

        if self.v6_upgrade:
            v_c = (self.c_var(c_idx) * c_valid.unsqueeze(-1).to(e_q_raw.dtype)).sum(dim=2) / c_cnt.to(e_q_raw.dtype)
            e_q = self.emb_drop(self.u_norm(e_q_raw + self.q_diff(q) * v_c))

        clock_past, clock_query = self._compute_projected_clock(c, t, valid, e_q.dtype)

        e_q_past, e_q_next = e_q[:, :-1], e_q[:, 1:]
        e_c_past = e_c[:, :-1] + clock_past
        e_c_next = e_c[:, 1:] + clock_query

        r_past = (r_hist[:, :-1].to(e_q.dtype) * valid[:, :-1].to(e_q.dtype)).unsqueeze(-1)
        one_minus_r = 1.0 - r_past

        # Specialized dual-GRU streams
        que_parts = [e_q_past * one_minus_r, e_c_past * one_minus_r, e_q_past * r_past, e_c_past * r_past]
        kc_parts = [e_c_past * one_minus_r, e_c_past * r_past]
        if self.v6_upgrade:
            # Pure-implicit learned IRT surprise: s_imp = r_past - sigmoid(q_all_b(q_past).detach())
            # Strictly pre-response causal (past q[:, :-1] & r[:, :-1] ONLY!) and zero external priors!
            v_past_f = valid[:, :-1].to(e_q.dtype).unsqueeze(-1)
            p_imp_past = torch.sigmoid(self.q_all_b(q[:, :-1]).detach().to(e_q.dtype))
            s_imp_past = (r_past - p_imp_past) * v_past_f
            f_imp_past = (p_imp_past * (1.0 - p_imp_past)) * v_past_f
            que_parts.extend([s_imp_past, f_imp_past])
            kc_parts.extend([s_imp_past, f_imp_past])
        que_in = torch.cat(que_parts, dim=-1)
        kc_in = torch.cat(kc_parts, dim=-1)

        h_q = self.gru_drop(self.que_gru(que_in)[0])  # [B, T, D]
        h_c = self.gru_drop(self.kc_gru(kc_in)[0])    # [B, T, D]
        if self.num_layers >= 2:
            h_q = h_q + self.gru_drop(self.que_gru2(self.que_res_norm(h_q))[0])
            h_c = h_c + self.gru_drop(self.kc_gru2(self.kc_res_norm(h_c))[0])
        if self.v6_upgrade:
            # Dual-timescale slow-EMA state: dampens long-window drift & high-switch variance!
            h_q_slow = _causal_ema_inclusive(h_q, 0.94)
            h_c_slow = _causal_ema_inclusive(h_c, 0.94)
            gq = torch.sigmoid(self.slow_q_gate(torch.cat([h_q, h_q_slow], dim=-1)))
            gc = torch.sigmoid(self.slow_c_gate(torch.cat([h_c, h_c_slow], dim=-1)))
            h_q = h_q + gq * (h_q_slow - h_q)
            h_c = h_c + gc * (h_c_slow - h_c)

        # 1) Indexed full-rank q_all
        q_next = q[:, 1:]
        u_q_all = self.q_all_mlp(h_q)
        z_q_all = (u_q_all * self.q_all_w(q_next)).sum(dim=-1) + self.q_all_b(q_next).squeeze(-1)

        # 2) Indexed full-rank multi-KC c_all
        c_next_idx = c_idx[:, 1:]      # [B, T, K]
        c_next_valid = c_valid[:, 1:]  # [B, T, K]
        c_next_cnt = c_cnt[:, 1:, 0].to(h_c.dtype)
        u_c_all = self.c_all_mlp(h_c)  # [B, T, D]
        c_scores = (u_c_all.unsqueeze(2) * self.c_all_w(c_next_idx)).sum(dim=-1) + self.c_all_b(c_next_idx).squeeze(-1)
        z_c_all = (c_scores * c_next_valid.to(c_scores.dtype)).sum(dim=-1) / c_next_cnt

        # 3) Concept-next and 4) Question-next
        qc_next = torch.cat([e_q_next, e_c_next], dim=-1)
        z_c_next = self.c_next_mlp(torch.cat([h_c, qc_next], dim=-1)).squeeze(-1)
        z_q_next = self.q_next_mlp(torch.cat([h_q, qc_next], dim=-1)).squeeze(-1)

        branches = {
            "q_all": z_q_all,
            "c_all": z_c_all,
            "c_next": z_c_next,
            "q_next": z_q_next,
        }
        stacked = torch.stack([z_q_all, z_c_all, z_c_next, z_q_next], dim=-1)
        w = F.softmax(self.branch_logits, dim=-1)
        logits = self.logit_scale * (w * stacked).sum(dim=-1) + self.logit_bias
        probs = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probs": probs,
            "branches": branches,
        }


class EquiKTv3(nn.Module):
    """Standalone Decoupled Implicit-Explicit Dual-Tower KT with Stop-Grad Volatility-Aware Fusion."""

    def __init__(self, cfg: EquiKTConfig):
        super().__init__()
        self.cfg = cfg

        # Tower 1: Pure Implicit Dual-GRU + Projected Clock (ZERO explicit summary-stat shortcuts)
        self.tower1 = ImplicitRecurrentTower(cfg)

        # Tower 2: Explicit Structural + Q-C Graph + SVD-MIRT + Session + Causal Forgetting Attention
        t2_cfg = EquiKTConfig(**cfg.to_dict())
        t2_cfg.arch_mode = "equikt"
        self.tower2 = EquiKT(t2_cfg)

        # Stop-Grad Volatility-Aware Calibrated Fusion Head
        # Inputs: [z1_det, z2_det, |z1 - z2|_det, vol_ctx_det (9 dims)] = 12 dims
        self.fusion_delta = float(cfg.fusion_delta)
        self.fusion_gate = nn.Sequential(
            nn.Linear(12, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )
        # Zero-init final layer so fusion begins at exact balanced 50/50 prior!
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.zeros_(self.fusion_gate[-1].bias)

        self.fusion_scale = nn.Parameter(torch.ones(1))
        self.fusion_bias = nn.Parameter(torch.zeros(1))

    def set_structural_priors(
        self,
        q_logit: np.ndarray,
        q_log_cnt: np.ndarray,
        svd_item_vec: Optional[np.ndarray] = None,
        qc_rows: Optional[np.ndarray] = None,
        qc_cols: Optional[np.ndarray] = None,
    ) -> None:
        # Tower 1 stays 100% pure implicit; Tower 2 receives strictly train-fold-only priors/SVD/graph.
        self.tower2.set_structural_priors(q_logit, q_log_cnt, svd_item_vec, qc_rows, qc_cols)

    def set_oof_priors(self, oof_q_logit: np.ndarray, oof_svd_item_vec: np.ndarray) -> None:
        self.tower2.set_oof_priors(oof_q_logit, oof_svd_item_vec)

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

        z1 = out1["logits"]
        z2 = out2["logits"]
        vol_ctx = out2["vol_ctx"]  # [B, T, 9], strictly pre-response causal

        # STRICT STOP-GRAD: fusion loss NEVER leaks gradients into Tower 1 or Tower 2!
        z1_det = z1.detach()
        z2_det = z2.detach()
        gate_in = torch.cat(
            [
                z1_det.unsqueeze(-1),
                z2_det.unsqueeze(-1),
                (z1_det - z2_det).abs().unsqueeze(-1),
                vol_ctx.detach().to(z1_det.dtype),
            ],
            dim=-1,
        )
        raw_gate = self.fusion_gate(gate_in).squeeze(-1)
        alpha = 0.5 + self.fusion_delta * torch.tanh(raw_gate)  # strictly in [0.5-delta, 0.5+delta]

        z_mix = (1.0 - alpha) * z1_det + alpha * z2_det
        logits = self.fusion_scale * z_mix + self.fusion_bias
        probs = torch.sigmoid(logits)

        return {
            "logits": logits,
            "probs": probs,
            "alpha": alpha,
            "tower1": out1,
            "tower2": out2,
            "branches": {
                "tower1": z1,
                "tower2": z2,
                "avg50": 0.5 * (z1 + z2),
            },
        }


def compute_equikt_v3_loss(
    outputs: Dict[str, Any],
    targets: torch.Tensor,
    smask: torch.Tensor,
    cfg: EquiKTConfig,
) -> Dict[str, torch.Tensor]:
    """Gradient-isolated dual-tower loss: L_tower1 (pure calibrated BCE) + L_tower2 + L_fusion."""
    mask = smask.bool()
    mask_f = mask.to(outputs["logits"].dtype)
    w_pos = _build_position_weights(mask_f, cfg.pos_weight_alpha)
    denom_all = w_pos.sum().clamp_min(1.0)
    denom_unw = mask_f.sum().clamp_min(1.0)
    y = targets.to(outputs["logits"].dtype)

    # 1) Tower 1 loss: pure calibrated pooled BCE + light calibrated branch aux (NO ranking volatility!)
    out1 = outputs["tower1"]
    t1_bce = (F.binary_cross_entropy_with_logits(out1["logits"], y, reduction="none") * w_pos).sum() / denom_all
    t1_aux_list = [
        (F.binary_cross_entropy_with_logits(b_z, y, reduction="none") * w_pos).sum() / denom_all
        for b_z in out1["branches"].values()
    ]
    t1_aux = torch.stack(t1_aux_list).mean()
    loss_t1 = t1_bce + 0.25 * t1_aux

    # 2) Tower 2 loss: full EquiKT v2 objective (pooled + seq-balanced + optional rank + aux)
    loss_t2_dict = compute_equikt_loss(outputs["tower2"], targets, smask, cfg)
    loss_t2 = loss_t2_dict["total"]

    # 3) Stop-grad Fusion Head loss: calibrated pooled + mild seq-balanced BCE + gentle balanced-prior reg
    z_f = outputs["logits"]
    elem_f = F.binary_cross_entropy_with_logits(z_f, y, reduction="none")
    f_pooled = (elem_f * w_pos).sum() / denom_all

    seq_cnt = w_pos.sum(dim=1)
    valid_seq = seq_cnt > 0
    if valid_seq.any():
        f_seq = ((elem_f * w_pos).sum(dim=1)[valid_seq] / seq_cnt[valid_seq]).mean()
    else:
        f_seq = f_pooled
    f_seq_w = min(0.15, cfg.seq_bce_weight)
    loss_f_main = (1.0 - f_seq_w) * f_pooled + f_seq_w * f_seq

    alpha = outputs["alpha"]
    prior_reg = (((alpha - 0.5) ** 2) * mask_f).sum() / denom_unw
    loss_fuse = loss_f_main + float(cfg.fusion_prior_weight) * prior_reg

    total = loss_t1 + loss_t2 + loss_fuse
    return {
        "total": total,
        "bce_pooled": f_pooled.detach(),
        "bce_seq": f_seq.detach(),
        "rank": loss_t2_dict["rank"].detach(),
        "aux": (0.5 * (t1_bce + loss_t2_dict["bce_pooled"])).detach(),
        "loss_t1": loss_t1.detach(),
        "loss_t2": loss_t2.detach(),
        "loss_fuse": loss_fuse.detach(),
        "alpha_mean": ((alpha * mask_f).sum() / denom_all).detach(),
        "alpha_std": alpha[mask].std().detach() if mask.any() else alpha.new_zeros(()),
    }


def build_equikt_model(cfg: EquiKTConfig) -> nn.Module:
    """Unified factory supporting all EquiKT model modes (v2, v3, v4, quad)."""
    if cfg.arch_mode == "equikt_v3":
        return EquiKTv3(cfg)
    if cfg.arch_mode == "implicit_gru":
        return ImplicitRecurrentTower(cfg)
    if cfg.arch_mode in (
        "equikt_v4",
        "equikt_v4_quad",
        "equikt_v5_penta",
        "equikt_v6_quad_slot",
        "equikt_v6_penta_slot",
        "equikt_v3_p2",
        "implicit_mamba",
        "implicit_akt",
        "implicit_tcn",
        "implicit_slot",
    ):
        from pykt.models.equikt_v4 import (
            EquiKTv4,
            ImplicitAKTTower,
            ImplicitMambaTower,
            ImplicitSlotMemoryTower,
            ImplicitTCNTower,
        )

        if cfg.arch_mode == "implicit_mamba":
            return ImplicitMambaTower(cfg)
        if cfg.arch_mode == "implicit_akt":
            return ImplicitAKTTower(cfg)
        if cfg.arch_mode == "implicit_tcn":
            return ImplicitTCNTower(cfg)
        if cfg.arch_mode == "implicit_slot":
            return ImplicitSlotMemoryTower(cfg)
        return EquiKTv4(cfg)
    return EquiKT(cfg)


def compute_any_equikt_loss(
    outputs: Dict[str, Any],
    targets: torch.Tensor,
    smask: torch.Tensor,
    cfg: EquiKTConfig,
    epoch: int = 1,
    teacher_z: Optional[torch.Tensor] = None,
    kd_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    if cfg.arch_mode == "equikt_v3":
        return compute_equikt_v3_loss(outputs, targets, smask, cfg)
    if cfg.arch_mode in (
        "equikt_v4",
        "equikt_v4_quad",
        "equikt_v5_penta",
        "equikt_v6_quad_slot",
        "equikt_v6_penta_slot",
        "equikt_v3_p2",
    ):
        from pykt.models.equikt_v4 import compute_equikt_v4_loss

        return compute_equikt_v4_loss(
            outputs, targets, smask, cfg, epoch=epoch, teacher_z=teacher_z, kd_mask=kd_mask
        )
    return compute_equikt_loss(outputs, targets, smask, cfg)


def _sync_dynamic_graph_buffers(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Resize dynamic Q-C graph edge buffers and restore prior flags before load_state_dict."""
    encoders = []
    if isinstance(model, EquiKT):
        encoders.append(("encoder.", model.encoder))
    elif isinstance(model, EquiKTv3):
        encoders.append(("tower2.encoder.", model.tower2.encoder))
    else:
        if hasattr(model, "tower2") and isinstance(model.tower2, EquiKT):
            encoders.append(("tower2.encoder.", model.tower2.encoder))
        if hasattr(model, "tower3") and isinstance(model.tower3, EquiKT):
            encoders.append(("tower3.encoder.", model.tower3.encoder))

    for prefix, enc in encoders:
        eq_key = f"{prefix}qc_edge_q"
        ec_key = f"{prefix}qc_edge_c"
        if eq_key in state_dict and ec_key in state_dict:
            enc.qc_edge_q = torch.empty_like(state_dict[eq_key])
            enc.qc_edge_c = torch.empty_like(state_dict[ec_key])
            if state_dict[eq_key].numel() > 0:
                enc.has_qc_graph = True
        ip_key = f"{prefix}item_prior_logit"
        if ip_key in state_dict and state_dict[ip_key].abs().sum().item() > 0:
            enc.has_item_prior = True
        svd_key = f"{prefix}svd_item_vec"
        if svd_key in state_dict and state_dict[svd_key].abs().sum().item() > 0:
            enc.has_svd = True


def load_equikt_checkpoint(path: str, map_location: str = "cpu") -> Tuple[nn.Module, EquiKTConfig, Dict[str, Any]]:
    """Load any saved EquiKT / EquiFormer / ImplicitGRU / EquiKTv3 checkpoint cleanly."""
    ckpt = torch.load(path, map_location=map_location)
    cfg = EquiKTConfig(**ckpt["config"])
    model = build_equikt_model(cfg)
    _sync_dynamic_graph_buffers(model, ckpt["state_dict"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(map_location)
    model.eval()
    return model, cfg, ckpt
