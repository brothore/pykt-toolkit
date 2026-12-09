"""AKTMoE: Standalone Mixture-of-Experts Attentive Knowledge Tracing model.

Registered independently as ``model_name = "akt_moe"`` without modifying the
original ``pykt/models/akt.py`` implementation.

Supports composable, strictly causal MoE upgrades over AKT:
1. Shared + Routed FFN-MoE in the Knowledge Retriever (and optionally QA Encoder)
   with Switch load-balancing loss and router z-loss.
2. Strictly causal student trajectory context extraction (purely from
   ``(c_{0..t}, q_{0..t}, r_{0..t-1})`` — zero timestamps, zero future/current
   response leakage) for regime-aware routing and hierarchical trajectory EMA
   routing smoothing.
3. Student-regime-conditioned Multi-Timescale Decay Attention MoE (adaptive
   per-step monotonic forgetting kernel per head).
4. Heterogeneous Calibrated Prediction-Head MoE combining an Additive IRT/Rasch
   anchor expert, a Factorized Bilinear expert, and specialized nonlinear MLP
   experts via convex calibrated gating.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_


CTX_DIM = 13


def compute_causal_trajectory_context(
    q_data: torch.Tensor,
    target: torch.Tensor,
    pid_data: Optional[torch.Tensor] = None,
    pid_embed_data: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute strictly causal student-trajectory features at every step t.

    At step ``t``, every feature depends ONLY on ``q_data[:, :t+1]`` (concepts),
    ``pid_data[:, :t+1]`` (questions), and ``target[:, :t]`` (strictly past
    responses ``r_0 .. r_{t-1}``). Current and future responses ``target[:, t:]``
    never influence position ``t``.

    Returns:
        Tensor of shape ``(B, L, CTX_DIM)`` in float32.
    """
    bsz, seqlen = q_data.shape
    device = q_data.device
    dtype = torch.float32

    if seqlen == 0:
        return torch.zeros((bsz, 0, CTX_DIM), device=device, dtype=dtype)

    # Strictly past responses: r_past[:, t] = target[:, t-1] for t >= 1, else 0.
    r_float = target.to(dtype=dtype)
    if seqlen > 1:
        r_past = F.pad(r_float[:, :-1], (1, 0), value=0.0)
    else:
        r_past = torch.zeros((bsz, 1), device=device, dtype=dtype)

    hist_len = torch.arange(seqlen, device=device, dtype=dtype).unsqueeze(0)  # (1, L)
    f_len = (torch.log1p(hist_len) / math.log(201.0)).expand(bsz, seqlen)

    # Cumulative and recent-window causal accuracy
    cum_r = torch.cumsum(r_past, dim=1)
    f_cum_acc = (cum_r + 1.0) / (hist_len + 2.0)

    def _window_acc(window: int) -> torch.Tensor:
        if seqlen > window:
            shifted = F.pad(cum_r[:, :-window], (window, 0), value=0.0)
        else:
            shifted = torch.zeros_like(cum_r)
        win_sum = cum_r - shifted
        win_cnt = torch.clamp(hist_len, max=float(window))
        return (win_sum + 1.0) / (win_cnt + 2.0)

    f_rec_acc5 = _window_acc(5)
    f_rec_acc15 = _window_acc(15)
    f_acc_trend = f_rec_acc5 - f_cum_acc

    # Strictly past response-switching rate:
    # sw_past[:, t] = I[r_{t-1} != r_{t-2}] for t >= 2, else 0.
    if seqlen >= 3:
        sw_raw = (target[:, 1:-1] != target[:, :-2]).to(dtype=dtype)
        sw_past = F.pad(sw_raw, (2, 0), value=0.0)
    else:
        sw_past = torch.zeros((bsz, seqlen), device=device, dtype=dtype)
    sw_cnt = torch.clamp(hist_len - 1.0, min=0.0)
    cum_sw = torch.cumsum(sw_past, dim=1)
    f_cum_switch = (cum_sw + 0.5) / (sw_cnt + 1.0)

    if seqlen > 10:
        sw_shifted = F.pad(cum_sw[:, :-10], (10, 0), value=0.0)
    else:
        sw_shifted = torch.zeros_like(cum_sw)
    f_rec_switch10 = (cum_sw - sw_shifted + 0.5) / (torch.clamp(sw_cnt, max=10.0) + 1.0)

    # Strictly past same-concept and same-question statistics (j < i)
    tril_mask = torch.ones((seqlen, seqlen), device=device, dtype=torch.bool).tril(diagonal=-1)
    tril_mask_b = tril_mask.unsqueeze(0)  # (1, L, L)
    r_col = r_float.unsqueeze(1)  # (B, 1, L), indexed by j

    same_c = (q_data.unsqueeze(2) == q_data.unsqueeze(1)) & tril_mask_b
    same_c_f = same_c.to(dtype=dtype)
    kc_cnt = same_c_f.sum(dim=-1)
    kc_pos = (same_c_f * r_col).sum(dim=-1)
    f_kc_cnt = torch.log1p(kc_cnt) / math.log(21.0)
    f_kc_acc = (kc_pos + 1.0) / (kc_cnt + 2.0)

    pos_idx = torch.arange(seqlen, device=device, dtype=torch.long).view(1, 1, seqlen)
    neg_one = torch.full((1, 1, 1), -1, device=device, dtype=torch.long)
    last_kc_pos = torch.where(same_c, pos_idx, neg_one).max(dim=-1).values
    cur_idx = torch.arange(seqlen, device=device, dtype=torch.long).view(1, seqlen)
    f_kc_recency = torch.where(
        last_kc_pos >= 0,
        1.0 / (1.0 + (cur_idx - last_kc_pos).to(dtype=dtype)),
        torch.zeros((bsz, seqlen), device=device, dtype=dtype),
    )

    if pid_data is not None:
        same_q = (pid_data.unsqueeze(2) == pid_data.unsqueeze(1)) & tril_mask_b
        same_q_f = same_q.to(dtype=dtype)
        q_cnt = same_q_f.sum(dim=-1)
        q_pos = (same_q_f * r_col).sum(dim=-1)
        f_q_cnt = torch.log1p(q_cnt) / math.log(5.0)
        f_q_acc = (q_pos + 1.0) / (q_cnt + 2.0)
    else:
        f_q_cnt = torch.zeros((bsz, seqlen), device=device, dtype=dtype)
        f_q_acc = torch.full((bsz, seqlen), 0.5, device=device, dtype=dtype)

    if pid_embed_data is not None:
        f_diff = torch.tanh(pid_embed_data.detach().squeeze(-1).to(dtype=dtype))
    else:
        f_diff = torch.zeros((bsz, seqlen), device=device, dtype=dtype)

    return torch.stack(
        [
            f_len,
            f_cum_acc,
            f_rec_acc5,
            f_rec_acc15,
            f_acc_trend,
            f_cum_switch,
            f_rec_switch10,
            f_kc_cnt,
            f_kc_acc,
            f_kc_recency,
            f_q_cnt,
            f_q_acc,
            f_diff,
        ],
        dim=-1,
    )


def causal_ema(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact strictly causal exponential moving average along dim=1.

    ``m_0 = x_0`` and ``m_t = alpha * x_t + (1 - alpha) * m_{t-1}``.
    Implemented as a single lower-triangular matrix multiply for speed.
    """
    if alpha >= 1.0 or x.size(1) <= 1:
        return x
    seqlen = x.size(1)
    device = x.device
    dtype = x.dtype
    decay = 1.0 - float(alpha)
    idx = torch.arange(seqlen, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (L, L), entry (t, j) = t - j
    valid = diff >= 0
    diff_safe = diff.clamp_min(0).to(dtype=dtype)
    weights = (decay ** diff_safe) * float(alpha)
    # Column j=0 receives (1 - alpha)^t instead of alpha * (1 - alpha)^t
    weights[:, 0] = decay ** idx.to(dtype=dtype)
    weights = weights * valid.to(dtype=dtype)
    return torch.matmul(weights.unsqueeze(0), x)


def _compute_switch_aux_losses(
    router_logits: torch.Tensor,
    probs: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Switch load-balancing loss and router z-loss.

    Args:
        router_logits: ``(..., E)`` pre-softmax logits.
        probs: ``(..., E)`` full softmax routing probabilities.
        top_k: number of selected experts (``0`` means soft dense gating).

    Returns:
        ``(balance_loss, z_loss)`` scalar tensors.
    """
    num_experts = probs.size(-1)
    flat_logits = router_logits.reshape(-1, num_experts)
    flat_probs = probs.reshape(-1, num_experts)

    # Mean router probability per expert P_e
    mean_prob = flat_probs.mean(dim=0)
    if top_k > 0 and top_k < num_experts:
        topk_idx = torch.topk(flat_probs, k=top_k, dim=-1).indices
        dispatch_mask = torch.zeros_like(flat_probs).scatter_(1, topk_idx, 1.0)
        frac_tokens = dispatch_mask.mean(dim=0) / float(top_k)
    else:
        # Soft dense gating: use argmax assignment fraction f_e (Switch form)
        top1_idx = flat_probs.argmax(dim=-1, keepdim=True)
        dispatch_mask = torch.zeros_like(flat_probs).scatter_(1, top1_idx, 1.0)
        frac_tokens = dispatch_mask.mean(dim=0)

    # Standard Switch Transformer load-balancing loss: E * sum_e (f_e * P_e)
    # Minimum is 1.0 under uniform routing.
    balance_loss = num_experts * torch.sum(frac_tokens * mean_prob)
    z_loss = torch.logsumexp(flat_logits, dim=-1).pow(2).mean()
    return balance_loss, z_loss


class _ExpertFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class MoEFeedForward(nn.Module):
    """DeepSeekMoE-style Shared + Routed FFN with token/state/hierarchical routing."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float,
        num_experts: int = 4,
        top_k: int = 0,
        use_shared_expert: bool = True,
        expert_d_ff: Optional[int] = None,
        routed_init_scale: float = 0.5,
        router_mode: str = "state",
        ctx_dim: int = CTX_DIM,
        router_temp: float = 1.0,
        router_noise_std: float = 0.0,
        traj_ema_alpha: float = 0.25,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError("MoEFeedForward requires num_experts >= 2")
        if router_mode not in ("token", "state", "hierarchical"):
            raise ValueError(f"Unsupported router_mode: {router_mode!r}")

        self.d_model = d_model
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.use_shared_expert = bool(use_shared_expert)
        self.router_mode = router_mode
        self.router_temp = float(router_temp)
        self.router_noise_std = float(router_noise_std)
        self.traj_ema_alpha = float(traj_ema_alpha)

        eff_d_ff = int(expert_d_ff) if expert_d_ff is not None else int(d_ff)
        if self.use_shared_expert:
            self.shared_expert = _ExpertFFN(d_model, d_ff, dropout)
        else:
            self.shared_expert = None

        self.experts = nn.ModuleList(
            [_ExpertFFN(d_model, eff_d_ff, dropout) for _ in range(self.num_experts)]
        )
        self.routed_scale = nn.Parameter(
            torch.tensor(float(routed_init_scale if self.use_shared_expert else 1.0))
        )

        # Router network(s)
        if router_mode == "token":
            self.router = nn.Linear(d_model, self.num_experts)
            self.traj_router = None
        elif router_mode == "state":
            self.router = nn.Sequential(
                nn.Linear(d_model + ctx_dim, max(16, d_model // 2)),
                nn.GELU(),
                nn.Linear(max(16, d_model // 2), self.num_experts),
            )
            self.traj_router = None
        else:  # hierarchical: token-step router + causal-EMA trajectory router
            self.router = nn.Linear(d_model + ctx_dim, self.num_experts)
            self.traj_router = nn.Sequential(
                nn.Linear(ctx_dim, max(16, d_model // 2)),
                nn.GELU(),
                nn.Linear(max(16, d_model // 2), self.num_experts),
            )

        self.last_weights: Optional[torch.Tensor] = None

    def forward(
        self, x: torch.Tensor, state_ctx: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.router_mode == "token" or state_ctx is None:
            logits = self.router(x)
        elif self.router_mode == "state":
            logits = self.router(torch.cat([x, state_ctx.to(x.dtype)], dim=-1))
        else:
            ctx = state_ctx.to(x.dtype)
            step_logits = self.router(torch.cat([x, ctx], dim=-1))
            traj_logits = causal_ema(self.traj_router(ctx), self.traj_ema_alpha)
            logits = step_logits + traj_logits

        if self.training and self.router_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.router_noise_std

        scaled_logits = logits / max(self.router_temp, 1e-4)
        full_probs = F.softmax(scaled_logits, dim=-1)
        bal_loss, z_loss = _compute_switch_aux_losses(scaled_logits, full_probs, self.top_k)

        if self.top_k > 0 and self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(full_probs, k=self.top_k, dim=-1)
            topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            weights = torch.zeros_like(full_probs).scatter_(-1, topk_idx, topk_weights)
        else:
            weights = full_probs

        self.last_weights = weights.detach()

        # Vectorized stack across small E (typically 4-8) for maximal GPU efficiency
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=-2)  # (B, L, E, D)
        routed_out = torch.sum(expert_outs * weights.unsqueeze(-1), dim=-2)  # (B, L, D)

        if self.shared_expert is not None:
            out = self.shared_expert(x) + self.routed_scale * routed_out
        else:
            out = routed_out

        return out, bal_loss, z_loss


class DynamicDecayMultiHeadAttention(nn.Module):
    """AKT Multi-Head Attention with optional regime-routed Decay-Rate MoE."""

    def __init__(
        self,
        d_model: int,
        d_feature: int,
        n_heads: int,
        dropout: float,
        kq_same: bool,
        bias: bool = True,
        emb_type: str = "qid",
        use_decay_moe: bool = False,
        num_decay_experts: int = 4,
        ctx_dim: int = CTX_DIM,
        router_mode: str = "state",
        traj_ema_alpha: float = 0.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.emb_type = emb_type
        self.d_k = d_feature
        self.h = n_heads
        self.kq_same = kq_same
        self.use_decay_moe = bool(use_decay_moe)
        self.num_decay_experts = int(num_decay_experts)
        self.router_mode = router_mode
        self.traj_ema_alpha = float(traj_ema_alpha)

        self.v_linear = nn.Linear(d_model, d_model, bias=bias)
        self.k_linear = nn.Linear(d_model, d_model, bias=bias)
        if not kq_same:
            self.q_linear = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.proj_bias = bias
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        if self.use_decay_moe:
            # Multi-timescale decay experts per head: span slow -> fast forgetting
            # softplus([-2.5, -0.8, 0.4, 1.8]) ≈ [0.08, 0.37, 0.91, 1.95]
            init_grid = torch.linspace(-2.5, 1.8, self.num_decay_experts)
            self.gamma_bank = nn.Parameter(
                init_grid.unsqueeze(0).repeat(n_heads, 1).clone()
            )  # (H, K)
            in_dim = ctx_dim if router_mode in ("state", "hierarchical") else d_model
            self.decay_router = nn.Linear(in_dim, n_heads * self.num_decay_experts)
            nn.init.zeros_(self.decay_router.weight)
            nn.init.zeros_(self.decay_router.bias)
            self.gammas = None
        else:
            self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
            torch.nn.init.xavier_uniform_(self.gammas)
            self.gamma_bank = None
            self.decay_router = None

        self.last_decay_weights: Optional[torch.Tensor] = None
        self._reset_parameters()

    def _reset_parameters(self):
        xavier_uniform_(self.k_linear.weight)
        xavier_uniform_(self.v_linear.weight)
        if not self.kq_same:
            xavier_uniform_(self.q_linear.weight)
        if self.proj_bias:
            constant_(self.k_linear.bias, 0.0)
            constant_(self.v_linear.bias, 0.0)
            if not self.kq_same:
                constant_(self.q_linear.bias, 0.0)
            constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        zero_pad: bool,
        pdiff: Optional[torch.Tensor] = None,
        state_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seqlen = q.size(0), q.size(1)
        device = q.device

        k_proj = self.k_linear(k).view(bsz, -1, self.h, self.d_k).transpose(1, 2)
        if not self.kq_same:
            q_proj = self.q_linear(q).view(bsz, -1, self.h, self.d_k).transpose(1, 2)
        else:
            q_proj = self.k_linear(q).view(bsz, -1, self.h, self.d_k).transpose(1, 2)
        v_proj = self.v_linear(v).view(bsz, -1, self.h, self.d_k).transpose(1, 2)

        bal_loss = torch.zeros((), device=device, dtype=q.dtype)
        z_loss = torch.zeros((), device=device, dtype=q.dtype)

        if self.use_decay_moe:
            router_in = (
                state_ctx.to(q.dtype)
                if (self.router_mode in ("state", "hierarchical") and state_ctx is not None)
                else q
            )
            raw_logits = self.decay_router(router_in)  # (B, L, H*K)
            if self.router_mode == "hierarchical" and state_ctx is not None:
                raw_logits = causal_ema(raw_logits, self.traj_ema_alpha)
            decay_logits = raw_logits.view(bsz, seqlen, self.h, self.num_decay_experts)
            decay_weights = F.softmax(decay_logits, dim=-1)  # (B, L, H, K)
            self.last_decay_weights = decay_weights.detach()
            bal_loss, z_loss = _compute_switch_aux_losses(decay_logits, decay_weights, top_k=0)

            pos_gammas = F.softplus(self.gamma_bank)  # (H, K)
            # Effective decay per (b, h, t, 1), strictly negative
            eff_gamma = -torch.einsum("blhk,hk->bhl", decay_weights, pos_gammas).unsqueeze(-1)
        else:
            eff_gamma = -F.softplus(self.gammas).unsqueeze(0)  # (1, H, 1, 1)

        if self.emb_type.find("pdiff") == -1:
            pdiff = None

        attn_out = _akt_attention(
            q_proj, k_proj, v_proj, self.d_k, mask, self.dropout, zero_pad, eff_gamma, pdiff
        )
        concat = attn_out.transpose(1, 2).contiguous().view(bsz, -1, self.d_model)
        return self.out_proj(concat), bal_loss, z_loss


def _akt_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d_k: int,
    mask: torch.Tensor,
    dropout: nn.Dropout,
    zero_pad: bool,
    neg_gamma: torch.Tensor,
    pdiff: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Device-safe AKT monotonic-decay attention supporting per-step ``neg_gamma``."""
    device = q.device
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    bsz, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

    x1 = torch.arange(seqlen, device=device).expand(seqlen, -1)
    x2 = x1.transpose(0, 1).contiguous()

    with torch.no_grad():
        scores_ = scores.masked_fill(mask == 0, -1e32)
        scores_ = F.softmax(scores_, dim=-1)
        scores_ = scores_ * mask.to(dtype=scores_.dtype)
        distcum_scores = torch.cumsum(scores_, dim=-1)
        disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)
        position_effect = torch.abs(x1 - x2)[None, None, :, :].to(dtype=scores_.dtype)
        dist_scores = torch.clamp((disttotal_scores - distcum_scores) * position_effect, min=0.0)
        dist_scores = dist_scores.sqrt().detach()

    if pdiff is None:
        total_effect = torch.clamp(torch.clamp((dist_scores * neg_gamma).exp(), min=1e-5), max=1e5)
    else:
        diff = pdiff.unsqueeze(1).expand(pdiff.shape[0], dist_scores.shape[1], pdiff.shape[1], pdiff.shape[2])
        diff = diff.sigmoid().exp()
        total_effect = torch.clamp(
            torch.clamp((dist_scores * neg_gamma * diff).exp(), min=1e-5), max=1e5
        )

    scores = scores * total_effect
    scores = scores.masked_fill(mask == 0, -1e32)
    scores = F.softmax(scores, dim=-1)

    if zero_pad:
        pad_zero = torch.zeros(bsz, head, 1, seqlen, device=device, dtype=scores.dtype)
        scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)

    scores = dropout(scores)
    return torch.matmul(scores, v)


class MoETransformerLayer(nn.Module):
    """AKT Transformer block with optional Decay-MoE attention and FFN-MoE."""

    def __init__(
        self,
        d_model: int,
        d_feature: int,
        d_ff: int,
        n_heads: int,
        dropout: float,
        kq_same: int,
        emb_type: str,
        has_ffn: bool = True,
        use_ffn_moe: bool = False,
        use_decay_moe: bool = False,
        moe_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        moe_kwargs = dict(moe_kwargs or {})
        kq_same_bool = kq_same == 1

        self.masked_attn_head = DynamicDecayMultiHeadAttention(
            d_model=d_model,
            d_feature=d_feature,
            n_heads=n_heads,
            dropout=dropout,
            kq_same=kq_same_bool,
            emb_type=emb_type,
            use_decay_moe=use_decay_moe,
            num_decay_experts=moe_kwargs.get("num_decay_experts", 4),
            ctx_dim=moe_kwargs.get("ctx_dim", CTX_DIM),
            router_mode=moe_kwargs.get("router_mode", "state"),
            traj_ema_alpha=moe_kwargs.get("traj_ema_alpha", 0.25),
        )
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.has_ffn = bool(has_ffn)
        self.use_ffn_moe = bool(use_ffn_moe) and self.has_ffn
        if not self.has_ffn:
            self.ffn_moe = None
            self.linear1 = None
            self.linear2 = None
            self.activation = None
            self.dropout = None
            self.layer_norm2 = None
            self.dropout2 = None
        elif self.use_ffn_moe:
            self.ffn_moe = MoEFeedForward(
                d_model=d_model,
                d_ff=d_ff,
                dropout=dropout,
                num_experts=moe_kwargs.get("num_experts", 4),
                top_k=moe_kwargs.get("top_k", 0),
                use_shared_expert=moe_kwargs.get("use_shared_expert", True),
                expert_d_ff=moe_kwargs.get("expert_d_ff", None),
                routed_init_scale=moe_kwargs.get("routed_init_scale", 0.5),
                router_mode=moe_kwargs.get("router_mode", "state"),
                ctx_dim=moe_kwargs.get("ctx_dim", CTX_DIM),
                router_temp=moe_kwargs.get("router_temp", 1.0),
                router_noise_std=moe_kwargs.get("router_noise_std", 0.0),
                traj_ema_alpha=moe_kwargs.get("traj_ema_alpha", 0.25),
            )
            self.linear1 = None
            self.linear2 = None
            self.activation = None
            self.dropout = None
            self.layer_norm2 = nn.LayerNorm(d_model)
            self.dropout2 = nn.Dropout(dropout)
        else:
            self.ffn_moe = None
            self.linear1 = nn.Linear(d_model, d_ff)
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.linear2 = nn.Linear(d_ff, d_model)
            self.layer_norm2 = nn.LayerNorm(d_model)
            self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        mask: int,
        query: torch.Tensor,
        key: torch.Tensor,
        values: torch.Tensor,
        apply_pos: bool = True,
        pdiff: Optional[torch.Tensor] = None,
        state_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqlen = query.size(1)
        device = query.device
        nopeek_mask = torch.triu(
            torch.ones((1, 1, seqlen, seqlen), device=device, dtype=torch.bool), diagonal=mask
        )
        src_mask = ~nopeek_mask

        query2, bal_attn, z_attn = self.masked_attn_head(
            query, key, values, mask=src_mask, zero_pad=(mask == 0), pdiff=pdiff, state_ctx=state_ctx
        )
        query = self.layer_norm1(query + self.dropout1(query2))

        bal_total = bal_attn
        z_total = z_attn
        if apply_pos and self.has_ffn:
            if self.use_ffn_moe:
                query2, bal_ffn, z_ffn = self.ffn_moe(query, state_ctx=state_ctx)
                bal_total = bal_total + bal_ffn
                z_total = z_total + z_ffn
            else:
                query2 = self.linear2(self.dropout(self.activation(self.linear1(query))))
            query = self.layer_norm2(query + self.dropout2(query2))

        return query, bal_total, z_total


class MoEArchitecture(nn.Module):
    """Two-stage AKT encoder + retriever with configurable MoE placement."""

    def __init__(
        self,
        n_question: int,
        n_blocks: int,
        d_model: int,
        d_feature: int,
        d_ff: int,
        n_heads: int,
        dropout: float,
        kq_same: int,
        emb_type: str,
        moe_placement: str = "retriever",
        use_decay_moe: bool = False,
        moe_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        if moe_placement not in ("none", "retriever", "all"):
            raise ValueError(f"Unsupported moe_placement: {moe_placement!r}")
        self.d_model = d_model
        self.moe_placement = moe_placement

        # QA Encoder (blocks_1): note blocks_1 operates on y which contains r_t,
        # so if FFN-MoE is enabled here, force token-only routing (blocks_2 masks y with < t).
        enc_moe_kwargs = dict(moe_kwargs or {})
        enc_moe_kwargs["router_mode"] = "token"

        self.blocks_1 = nn.ModuleList(
            [
                MoETransformerLayer(
                    d_model=d_model,
                    d_feature=d_model // n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    n_heads=n_heads,
                    kq_same=kq_same,
                    emb_type=emb_type,
                    use_ffn_moe=(moe_placement == "all"),
                    use_decay_moe=False,
                    moe_kwargs=enc_moe_kwargs,
                )
                for _ in range(n_blocks)
            ]
        )

        # blocks_2 alternates:
        #   even index (flag_first=True): Question Self-Attn (apply_pos=False)
        #   odd index  (flag_first=False): Knowledge Retriever Cross-Attn (apply_pos=True, mask=0)
        blocks_2 = []
        for idx in range(n_blocks * 2):
            is_retriever = idx % 2 == 1
            blocks_2.append(
                MoETransformerLayer(
                    d_model=d_model,
                    d_feature=d_model // n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    n_heads=n_heads,
                    kq_same=kq_same,
                    emb_type=emb_type,
                    has_ffn=is_retriever,
                    use_ffn_moe=(is_retriever and moe_placement in ("retriever", "all")),
                    use_decay_moe=(is_retriever and use_decay_moe),
                    moe_kwargs=moe_kwargs,
                )
            )
        self.blocks_2 = nn.ModuleList(blocks_2)

    def forward(
        self,
        q_embed_data: torch.Tensor,
        qa_embed_data: torch.Tensor,
        pid_embed_data: Optional[torch.Tensor],
        state_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = qa_embed_data
        x = q_embed_data
        device = q_embed_data.device
        dtype = q_embed_data.dtype
        bal_loss = torch.zeros((), device=device, dtype=dtype)
        z_loss = torch.zeros((), device=device, dtype=dtype)

        for block in self.blocks_1:
            y, bl, zl = block(mask=1, query=y, key=y, values=y, pdiff=pid_embed_data, state_ctx=None)
            bal_loss = bal_loss + bl
            z_loss = z_total_add(z_loss, zl)

        flag_first = True
        for block in self.blocks_2:
            if flag_first:
                x, bl, zl = block(
                    mask=1,
                    query=x,
                    key=x,
                    values=x,
                    apply_pos=False,
                    pdiff=pid_embed_data,
                    state_ctx=None,
                )
                flag_first = False
            else:
                x, bl, zl = block(
                    mask=0,
                    query=x,
                    key=x,
                    values=y,
                    apply_pos=True,
                    pdiff=pid_embed_data,
                    state_ctx=state_ctx,
                )
                flag_first = True
            bal_loss = bal_loss + bl
            z_loss = z_total_add(z_loss, zl)

        return x, bal_loss, z_loss


def z_total_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


class MoEPredictionHead(nn.Module):
    """Calibrated Prediction-Head MoE compatible with pyKT ``model.out(concat_q)``.

    Accepts ``concat_q`` of shape ``(..., 2 * d_model + ctx_dim)`` (or
    ``(..., 2 * d_model)`` when ``use_state_ctx=False``) and returns ``(..., 1)``
    logits, so pyKT's ``evaluate_model.py`` early-fusion path works seamlessly.
    """

    def __init__(
        self,
        d_model: int,
        final_fc_dim: int,
        dropout: float,
        mode: str = "heterogeneous",
        num_mlp_experts: int = 2,
        use_state_ctx: bool = True,
        ctx_dim: int = CTX_DIM,
        router_mode: str = "state",
        router_temp: float = 1.0,
        traj_ema_alpha: float = 0.25,
        detach_experts: bool = False,
        mlp_width: Optional[int] = None,
        keep_expert_grad: bool = False,
        head_router_traj_only: bool = False,
    ):
        super().__init__()
        if mode not in ("heterogeneous", "heterogeneous_v2", "mlp_moe"):
            raise ValueError(f"Unsupported head_moe_mode: {mode!r}")
        self.d_model = int(d_model)
        self.mode = mode
        self.use_state_ctx = bool(use_state_ctx)
        self.ctx_dim = int(ctx_dim) if self.use_state_ctx else 0
        self.router_mode = router_mode
        self.router_temp = float(router_temp)
        self.traj_ema_alpha = float(traj_ema_alpha)
        self.detach_experts = bool(detach_experts)
        self.keep_expert_grad = bool(keep_expert_grad)
        self.head_router_traj_only = bool(head_router_traj_only)

        hidden1 = int(mlp_width) if mlp_width is not None else max(64, int(final_fc_dim) // 2)
        hidden2 = max(32, hidden1 // 2)

        def _make_mlp(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, hidden1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden2, 1),
            )

        self.bilin_stu_bias = None
        self.ctx_mlp_expert = None

        if mode == "heterogeneous":
            # Expert 0: Additive Rasch/IRT Anchor (structurally preserves item ease ranking!)
            self.irt_ability = nn.Sequential(
                nn.Linear(d_model + self.ctx_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            self.irt_ease = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            # Expert 1: Normalized Bilinear Skill-Item Alignment (low-variance interaction!)
            self.bilin_u = nn.Linear(d_model, d_model)
            self.bilin_v = nn.Linear(d_model, d_model)
            self.bilin_norm_u = nn.LayerNorm(d_model)
            self.bilin_norm_v = nn.LayerNorm(d_model)
            self.bilin_scale = nn.Parameter(torch.tensor(1.0))
            self.bilin_bias = nn.Linear(d_model, 1)

            # Experts 2..M-1: Specialized nonlinear MLP experts
            self.mlp_experts = nn.ModuleList(
                [_make_mlp(2 * d_model) for _ in range(int(num_mlp_experts))]
            )
            self.num_experts = 2 + int(num_mlp_experts)
        elif mode == "heterogeneous_v2":
            # Upgraded 4-way Orthogonal Heterogeneous Experts (from Retrospective #2):
            # Expert 0: Pure Additive Rasch/IRT Anchor (zero raw-ctx jitter, lowest Std!)
            self.irt_ability = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            self.irt_ease = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            # Expert 1: Fully Calibrated Bilinear (with BOTH student-ability & item-ease biases!)
            self.bilin_u = nn.Linear(d_model, d_model)
            self.bilin_v = nn.Linear(d_model, d_model)
            self.bilin_norm_u = nn.LayerNorm(d_model)
            self.bilin_norm_v = nn.LayerNorm(d_model)
            self.bilin_scale = nn.Parameter(torch.tensor(1.0))
            self.bilin_stu_bias = nn.Linear(d_model, 1)
            self.bilin_bias = nn.Linear(d_model, 1)

            # Expert 2: Pure AKT-style nonlinear MLP on [d_out, q_emb]
            # Expert 3: Causal-Context-Enhanced MLP on [d_out, q_emb, ctx] (replaces redundant MLP2!)
            n_pure_mlp = max(1, int(num_mlp_experts) - 1)
            self.mlp_experts = nn.ModuleList([_make_mlp(2 * d_model) for _ in range(n_pure_mlp)])
            self.ctx_mlp_expert = _make_mlp(2 * d_model + self.ctx_dim)
            self.num_experts = 2 + n_pure_mlp + 1
        else:
            self.irt_ability = None
            self.irt_ease = None
            self.bilin_u = None
            self.bilin_v = None
            self.mlp_experts = nn.ModuleList(
                [_make_mlp(2 * d_model) for _ in range(int(num_mlp_experts))]
            )
            self.num_experts = int(num_mlp_experts)

        if self.head_router_traj_only and self.use_state_ctx:
            # Ultra-smooth student-regime head gate: eliminates step-to-step q_emb flicker!
            self.router = None
            self.traj_router = nn.Sequential(
                nn.Linear(self.ctx_dim, max(32, d_model // 2)),
                nn.GELU(),
                nn.Linear(max(32, d_model // 2), self.num_experts),
            )
        else:
            router_in_dim = 2 * d_model + self.ctx_dim
            self.router = nn.Sequential(
                nn.Linear(router_in_dim, max(32, d_model)),
                nn.GELU(),
                nn.Linear(max(32, d_model), self.num_experts),
            )
            if router_mode == "hierarchical" and self.use_state_ctx:
                self.traj_router = nn.Sequential(
                    nn.Linear(self.ctx_dim, max(16, d_model // 2)),
                    nn.GELU(),
                    nn.Linear(max(16, d_model // 2), self.num_experts),
                )
            else:
                self.traj_router = None

        self.last_weights: Optional[torch.Tensor] = None
        self.last_expert_logits: Optional[torch.Tensor] = None
        self.last_bal_loss: Optional[torch.Tensor] = None
        self.last_z_loss: Optional[torch.Tensor] = None

    def forward(self, concat_q: torch.Tensor) -> torch.Tensor:
        d = self.d_model
        d_out = concat_q[..., :d]
        q_emb = concat_q[..., d : 2 * d]
        dq = concat_q[..., : 2 * d]
        ctx = concat_q[..., 2 * d :] if self.use_state_ctx and concat_q.size(-1) > 2 * d else None

        expert_logits: List[torch.Tensor] = []
        if self.mode == "heterogeneous":
            ab_in = torch.cat([d_out, ctx], dim=-1) if ctx is not None else d_out
            z_irt = self.irt_ability(ab_in) + self.irt_ease(q_emb)
            u = self.bilin_norm_u(self.bilin_u(d_out))
            v = self.bilin_norm_v(self.bilin_v(q_emb))
            z_bilin = (
                self.bilin_scale * torch.sum(u * v, dim=-1, keepdim=True) / math.sqrt(float(d))
                + self.bilin_bias(q_emb)
            )
            expert_logits.append(z_irt)
            expert_logits.append(z_bilin)
        elif self.mode == "heterogeneous_v2":
            # Expert 0: Pure additive IRT (no raw ctx noise)
            z_irt = self.irt_ability(d_out) + self.irt_ease(q_emb)
            # Expert 1: Calibrated Bilinear (with student + item biases)
            u = self.bilin_norm_u(self.bilin_u(d_out))
            v = self.bilin_norm_v(self.bilin_v(q_emb))
            z_bilin = (
                self.bilin_scale * torch.sum(u * v, dim=-1, keepdim=True) / math.sqrt(float(d))
                + self.bilin_stu_bias(d_out)
                + self.bilin_bias(q_emb)
            )
            expert_logits.append(z_irt)
            expert_logits.append(z_bilin)

        for mlp in self.mlp_experts:
            expert_logits.append(mlp(dq))
        if self.ctx_mlp_expert is not None:
            ctx_in = concat_q if ctx is not None else dq
            expert_logits.append(self.ctx_mlp_expert(ctx_in))

        stacked = torch.cat(expert_logits, dim=-1)  # (..., M)
        self.last_expert_logits = (
            stacked if (self.training and self.keep_expert_grad) else stacked.detach()
        )

        if self.head_router_traj_only and self.traj_router is not None and ctx is not None:
            raw_traj = self.traj_router(ctx)
            logits = causal_ema(raw_traj, self.traj_ema_alpha) if concat_q.dim() == 3 else raw_traj
        else:
            router_in = concat_q if ctx is not None else dq
            logits = self.router(router_in)
            if self.traj_router is not None and ctx is not None and concat_q.dim() == 3:
                logits = logits + causal_ema(self.traj_router(ctx), self.traj_ema_alpha)

        scaled_logits = logits / max(self.router_temp, 1e-4)
        weights = F.softmax(scaled_logits, dim=-1)
        self.last_weights = weights.detach()

        bal_loss, z_loss = _compute_switch_aux_losses(scaled_logits, weights, top_k=0)
        self.last_bal_loss = bal_loss
        self.last_z_loss = z_loss

        expert_for_mix = stacked.detach() if (self.detach_experts and self.training) else stacked
        mixed_logit = torch.sum(weights * expert_for_mix, dim=-1, keepdim=True)
        return mixed_logit


class DualRecurrentExpert(nn.Module):
    """Expert 2 (V2): Strictly causal independent Dual-Stream GRU (Que-KC + KC-only).

    Uses O(B * L * d) indexed low-rank item readout so VRAM stays tiny even on
    large question banks (Peiyou, ASSIST2009). At step t, strictly consumes only
    past interactions 0..t-1 (zero current/future response leakage).
    """

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_rec: int = 96,
        q_rank: int = 16,
        dropout: float = 0.3,
        q_reg: float = 1e-4,
    ):
        super().__init__()
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.d_rec = int(d_rec)
        self.q_reg = float(q_reg)
        self.drop = nn.Dropout(dropout)

        self.c_in_emb = nn.Embedding(self.n_question, self.d_rec)
        self.cr_emb = nn.Embedding(2 * self.n_question, self.d_rec)
        self.c_out_emb = nn.Embedding(self.n_question, self.d_rec)
        self.c_bias = nn.Embedding(self.n_question, 1)
        nn.init.zeros_(self.c_bias.weight)

        if self.n_pid > 0:
            self.q_in_low = nn.Embedding(self.n_pid + 1, q_rank)
            self.q_in_proj = nn.Linear(q_rank, self.d_rec, bias=False)
            self.q_out_low = nn.Embedding(self.n_pid + 1, q_rank)
            self.q_out_proj = nn.Linear(q_rank, self.d_rec, bias=False)
            self.q_bias = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.q_bias.weight)
            nn.init.normal_(self.q_in_low.weight, std=0.05)
            nn.init.normal_(self.q_out_low.weight, std=0.05)
        else:
            self.q_in_low = None
            self.q_in_proj = None
            self.q_out_low = None
            self.q_out_proj = None
            self.q_bias = None

        self.que_gru = nn.GRU(self.d_rec, self.d_rec, batch_first=True)
        self.kc_gru = nn.GRU(self.d_rec, self.d_rec, batch_first=True)
        self.norm_hq = nn.LayerNorm(self.d_rec)
        self.norm_hc = nn.LayerNorm(self.d_rec)
        self.norm_qq = nn.LayerNorm(self.d_rec)
        self.norm_qc = nn.LayerNorm(self.d_rec)
        self.scale_q = nn.Parameter(torch.tensor(1.5))
        self.scale_c = nn.Parameter(torch.tensor(1.5))
        self.ability_head = nn.Sequential(
            nn.Linear(2 * self.d_rec, self.d_rec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_rec, 1),
        )

    def forward(
        self,
        q_data: torch.Tensor,
        qa_target: torch.Tensor,
        pid_data: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = q_data.shape
        device = q_data.device

        if seqlen > 1:
            c_prev = F.pad(q_data[:, :-1], (1, 0), value=0)
            r_prev = F.pad(qa_target[:, :-1], (1, 0), value=0)
        else:
            c_prev = torch.zeros_like(q_data)
            r_prev = torch.zeros_like(qa_target)
        valid_prev = (torch.arange(seqlen, device=device) > 0).float().view(1, seqlen, 1)

        cr_idx = c_prev + r_prev * self.n_question
        x_kc = valid_prev * self.drop(self.c_in_emb(c_prev) + self.cr_emb(cr_idx))

        reg = torch.zeros((), device=device, dtype=x_kc.dtype)
        q_in_reg = torch.zeros((), device=device, dtype=x_kc.dtype)
        if self.n_pid > 0 and pid_data is not None:
            q_prev = F.pad(pid_data[:, :-1], (1, 0), value=0) if seqlen > 1 else torch.zeros_like(pid_data)
            q_in_vec = self.q_in_low(q_prev)
            x_que = x_kc + valid_prev * self.drop(self.q_in_proj(q_in_vec))
            q_in_reg = q_in_vec.pow(2).mean() * self.q_reg
        else:
            x_que = x_kc

        h_q, _ = self.que_gru(x_que)
        h_c, _ = self.kc_gru(x_kc)

        qry_c = self.c_out_emb(q_data)
        ease = self.c_bias(q_data)
        if self.n_pid > 0 and pid_data is not None:
            q_out_vec = self.q_out_low(pid_data)
            qry_q = qry_c + self.q_out_proj(q_out_vec)
            qb = self.q_bias(pid_data)
            ease = ease + qb
            reg = (q_out_vec.pow(2).mean() + qb.pow(2).mean()) * self.q_reg + q_in_reg
        else:
            qry_q = qry_c

        inv_sqrt = 1.0 / math.sqrt(float(self.d_rec))
        dot_q = self.scale_q * (self.norm_hq(h_q) * self.norm_qq(qry_q)).sum(dim=-1, keepdim=True) * inv_sqrt
        dot_c = self.scale_c * (self.norm_hc(h_c) * self.norm_qc(qry_c)).sum(dim=-1, keepdim=True) * inv_sqrt
        ab = self.ability_head(self.drop(torch.cat([h_q, h_c], dim=-1)))
        return dot_q + dot_c + ab + ease, reg


class EnhancedDualRecurrentExpert(nn.Module):
    """Expert 2 (V3): Peer-Strength Attention-Free Dual-Stream GRU with Rasch + LowRankQ.

    Upgrades DualRecurrentExpert to match AKT's item expressivity (Rasch difficulty
    interaction + LowRankQ + query-conditioned nonlinear interaction readout) while
    remaining 100% attention-free (Markovian gated recurrent state compression) to
    preserve low student-AUC variance and strong Bottom-10% gains.
    """

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_rec: int = 96,
        q_rank: int = 16,
        dropout: float = 0.35,
        q_reg: float = 3e-4,
        l2: float = 1e-5,
    ):
        super().__init__()
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.d_rec = int(d_rec)
        self.q_reg = float(q_reg)
        self.l2 = float(l2)
        self.drop = nn.Dropout(dropout)

        self.c_emb = nn.Embedding(self.n_question, self.d_rec)
        self.cr_emb = nn.Embedding(2 * self.n_question, self.d_rec)
        self.c_bias = nn.Embedding(self.n_question, 1)
        nn.init.zeros_(self.c_bias.weight)

        if self.n_pid > 0:
            self.diff_param = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.diff_param.weight)
            self.c_diff = nn.Embedding(self.n_question + 1, self.d_rec)
            self.r_diff = nn.Embedding(2, self.d_rec)
            self.q_low = nn.Embedding(self.n_pid + 1, q_rank)
            self.q_proj = nn.Linear(q_rank, self.d_rec, bias=False)
            nn.init.normal_(self.q_low.weight, std=0.05)
            self.q_bias = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.q_bias.weight)
        else:
            self.diff_param = None
            self.c_diff = None
            self.r_diff = None
            self.q_low = None
            self.q_proj = None
            self.q_bias = None

        self.que_gru = nn.GRU(self.d_rec, self.d_rec, batch_first=True)
        self.kc_gru = nn.GRU(self.d_rec, self.d_rec, batch_first=True)
        self.norm_hq = nn.LayerNorm(self.d_rec)
        self.norm_hc = nn.LayerNorm(self.d_rec)
        self.norm_qq = nn.LayerNorm(self.d_rec)
        self.norm_qc = nn.LayerNorm(self.d_rec)
        self.scale_q = nn.Parameter(torch.tensor(1.5))
        self.scale_c = nn.Parameter(torch.tensor(1.5))

        # Query-conditioned nonlinear interaction readout: [h_q, h_c, qry_q, h_q * qry_q]
        self.readout = nn.Sequential(
            nn.Linear(4 * self.d_rec, 2 * self.d_rec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_rec, self.d_rec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_rec, 1),
        )

    def forward(
        self,
        q_data: torch.Tensor,
        qa_target: torch.Tensor,
        pid_data: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = q_data.shape
        device = q_data.device

        # Current question representation (strictly response-free!)
        qry_c = self.c_emb(q_data)
        ease = self.c_bias(q_data)
        reg = torch.zeros((), device=device, dtype=qry_c.dtype)

        if self.n_pid > 0 and pid_data is not None:
            d_cur = self.diff_param(pid_data)
            c_df = self.c_diff(q_data)
            ql = self.q_low(pid_data)
            q_res = self.drop(self.q_proj(ql))
            qry_q = qry_c + d_cur * c_df + q_res
            qb = self.q_bias(pid_data)
            ease = ease + qb
            reg = (d_cur ** 2.0).sum() * self.l2 + (ql.pow(2).mean() + qb.pow(2).mean()) * self.q_reg
        else:
            d_cur = None
            c_df = None
            qry_q = qry_c

        # Past interactions strictly shifted right by 1 step (0..t-1 only -> bit-exact causality!)
        cr_cur = self.cr_emb(q_data + qa_target * self.n_question)
        x_kc_cur = qry_c + cr_cur
        if self.n_pid > 0 and pid_data is not None and d_cur is not None and c_df is not None:
            x_que_cur = qry_q + cr_cur + d_cur * self.r_diff(qa_target)
        else:
            x_que_cur = x_kc_cur

        if seqlen > 1:
            x_kc = F.pad(x_kc_cur[:, :-1, :], (0, 0, 1, 0), value=0.0)
            x_que = F.pad(x_que_cur[:, :-1, :], (0, 0, 1, 0), value=0.0)
        else:
            x_kc = torch.zeros_like(x_kc_cur)
            x_que = torch.zeros_like(x_que_cur)
        valid_prev = (torch.arange(seqlen, device=device) > 0).to(qry_c.dtype).view(1, seqlen, 1)
        x_kc = self.drop(x_kc) * valid_prev
        x_que = self.drop(x_que) * valid_prev

        h_q, _ = self.que_gru(x_que)
        h_c, _ = self.kc_gru(x_kc)

        hq_n = self.norm_hq(h_q)
        hc_n = self.norm_hc(h_c)
        qq_n = self.norm_qq(qry_q)
        qc_n = self.norm_qc(qry_c)

        inv_sqrt = 1.0 / math.sqrt(float(self.d_rec))
        dot_q = self.scale_q * (hq_n * qq_n).sum(dim=-1, keepdim=True) * inv_sqrt
        dot_c = self.scale_c * (hc_n * qc_n).sum(dim=-1, keepdim=True) * inv_sqrt
        inter = torch.cat([hq_n, hc_n, qq_n, hq_n * qq_n], dim=-1)
        return dot_q + dot_c + self.readout(self.drop(inter)) + ease, reg


class KCMemoryConvExpert(nn.Module):
    """Expert 3 (V2): Exact Same-KC Recency Memory + Multi-Scale Causal Conv Expert.

    Attends strictly over past occurrences j < i of the EXACT current concept c_i
    with learned multi-head log-recency decay, fused with strictly past local
    causal convolutions (k=3, k=7) to track streaks, bursts, and revisits.
    """

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_mem: int = 64,
        q_rank: int = 16,
        n_heads: int = 4,
        dropout: float = 0.3,
        ctx_dim: int = CTX_DIM,
        q_reg: float = 1e-4,
        compact_readout: bool = False,
    ):
        super().__init__()
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.d_mem = int(d_mem)
        self.n_heads = int(n_heads)
        self.d_head = self.d_mem // self.n_heads
        self.q_reg = float(q_reg)
        self.compact_readout = bool(compact_readout)
        self.drop = nn.Dropout(dropout)

        self.c_emb = nn.Embedding(self.n_question, self.d_mem)
        self.cr_emb = nn.Embedding(2 * self.n_question, self.d_mem)
        self.c_bias = nn.Embedding(self.n_question, 1)
        nn.init.zeros_(self.c_bias.weight)

        if self.n_pid > 0:
            self.q_low = nn.Embedding(self.n_pid + 1, q_rank)
            self.q_proj = nn.Linear(q_rank, self.d_mem, bias=False)
            self.q_bias = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.q_bias.weight)
            nn.init.normal_(self.q_low.weight, std=0.05)
        else:
            self.q_low = None
            self.q_proj = None
            self.q_bias = None

        self.q_lin = nn.Linear(self.d_mem, self.d_mem)
        self.k_lin = nn.Linear(self.d_mem, self.d_mem)
        self.v_lin = nn.Linear(self.d_mem, self.d_mem)
        self.mem_out = nn.Linear(self.d_mem, self.d_mem)
        self.recency_decay = nn.Parameter(torch.linspace(-1.5, 1.0, self.n_heads))
        self.unseen_kc_vec = nn.Parameter(torch.zeros(1, 1, self.d_mem))

        # Strictly causal multi-scale convolutions over shifted past interactions
        self.conv3 = nn.Conv1d(self.d_mem, self.d_mem, kernel_size=3)
        self.conv7 = nn.Conv1d(self.d_mem, self.d_mem, kernel_size=7)
        self.conv_proj = nn.Linear(2 * self.d_mem, self.d_mem)
        self.mem_norm = nn.LayerNorm(self.d_mem)
        self.conv_norm = nn.LayerNorm(self.d_mem)

        if self.compact_readout:
            self.q_norm = nn.LayerNorm(self.d_mem)
            self.bilin_scale = nn.Parameter(torch.tensor(1.0))
            self.readout = nn.Sequential(
                nn.Linear(3 * self.d_mem + ctx_dim, self.d_mem * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_mem * 2, 1),
            )
        else:
            self.q_norm = None
            self.bilin_scale = None
            self.readout = nn.Sequential(
                nn.Linear(3 * self.d_mem + ctx_dim, self.d_mem * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_mem * 2, self.d_mem),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_mem, 1),
            )

    def forward(
        self,
        q_data: torch.Tensor,
        qa_target: torch.Tensor,
        pid_data: Optional[torch.Tensor],
        state_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = q_data.shape
        device = q_data.device

        cur_q = self.c_emb(q_data)
        ease = self.c_bias(q_data)
        reg = torch.zeros((), device=device, dtype=cur_q.dtype)
        if self.n_pid > 0 and pid_data is not None:
            ql = self.q_low(pid_data)
            cur_q = cur_q + self.q_proj(ql)
            qb = self.q_bias(pid_data)
            ease = ease + qb
            reg = (ql.pow(2).mean() + qb.pow(2).mean()) * self.q_reg

        if self.compact_readout:
            cur_q_in = self.drop(cur_q)
            inter_vec = cur_q_in + self.drop(self.cr_emb(q_data + qa_target * self.n_question))
        else:
            cur_q_in = cur_q
            inter_vec = cur_q + self.cr_emb(q_data + qa_target * self.n_question)

        # 1. Exact Same-KC Recency-Weighted Memory (strictly j < i)
        tril = torch.ones((seqlen, seqlen), device=device, dtype=torch.bool).tril(diagonal=-1)
        same_c = (q_data.unsqueeze(2) == q_data.unsqueeze(1)) & tril.unsqueeze(0)  # (B, L, L)
        has_same = same_c.any(dim=-1, keepdim=True)  # (B, L, 1)

        Q = self.q_lin(cur_q_in).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_lin(cur_q_in).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_lin(inter_vec).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)

        idx = torch.arange(seqlen, device=device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()  # (L, L)
        log_dist = torch.log1p(dist).view(1, 1, seqlen, seqlen)
        decay = F.softplus(self.recency_decay).view(1, self.n_heads, 1, 1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(float(self.d_head)) - decay * log_dist
        mask_h = same_c.unsqueeze(1)  # (B, 1, L, L)
        scores = scores.masked_fill(~mask_h, -1e9)
        attn = F.softmax(scores, dim=-1) * mask_h.to(scores.dtype)
        attn = self.drop(attn)
        mem = torch.matmul(attn, V).transpose(1, 2).contiguous().view(bsz, seqlen, self.d_mem)
        mem = self.mem_out(mem)
        mem = torch.where(has_same, mem, self.unseen_kc_vec.expand(bsz, seqlen, -1))
        mem = self.mem_norm(mem)

        # 2. Multi-Scale Causal Interaction Convolution on strictly shifted past interactions (< t)
        if seqlen > 1:
            v_prev = F.pad(inter_vec[:, :-1, :], (0, 0, 1, 0), value=0.0)
        else:
            v_prev = torch.zeros_like(inter_vec)
        valid_prev = (torch.arange(seqlen, device=device) > 0).to(cur_q.dtype).view(1, seqlen, 1)
        v_prev = (v_prev * valid_prev).transpose(1, 2)  # (B, D, L)

        c3 = F.gelu(self.conv3(F.pad(v_prev, (2, 0))))
        c7 = F.gelu(self.conv7(F.pad(v_prev, (6, 0))))
        conv_feat = self.conv_norm(self.conv_proj(torch.cat([c3, c7], dim=1).transpose(1, 2)))

        if self.compact_readout:
            qn = self.q_norm(cur_q)
            bilin = self.bilin_scale * (mem * qn).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_mem))
            feat = torch.cat([mem, conv_feat, qn, state_ctx.to(cur_q.dtype)], dim=-1)
            return self.readout(self.drop(feat)) + bilin + ease, reg
        feat = torch.cat([mem, conv_feat, cur_q, state_ctx.to(cur_q.dtype)], dim=-1)
        return self.readout(feat) + ease, reg


class _PowerLawCausalBlock(nn.Module):
    """Single strictly causal Power-Law + Soft Same-KC/Same-Q Boosted Cross-Attention block."""

    def __init__(self, d_mem: int, n_heads: int, dropout: float, use_q_boost: bool = True):
        super().__init__()
        self.d_mem = int(d_mem)
        self.n_heads = int(n_heads)
        self.d_head = self.d_mem // self.n_heads
        self.q_lin = nn.Linear(self.d_mem, self.d_mem)
        self.k_lin = nn.Linear(self.d_mem, self.d_mem)
        self.v_lin = nn.Linear(self.d_mem, self.d_mem)
        self.o_lin = nn.Linear(self.d_mem, self.d_mem)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(self.d_mem)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_mem, 2 * self.d_mem),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_mem, self.d_mem),
        )
        self.norm2 = nn.LayerNorm(self.d_mem)
        # Cognitive forgetting & revisit affinity parameters (per head)
        self.log_decay = nn.Parameter(torch.linspace(-1.0, 1.0, self.n_heads))
        self.kc_boost = nn.Parameter(torch.full((self.n_heads,), 0.5))
        self.q_boost = nn.Parameter(torch.full((self.n_heads,), 0.3)) if use_q_boost else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        log_dist: torch.Tensor,
        same_c: torch.Tensor,
        same_q: Optional[torch.Tensor],
        strict_past: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = query.shape
        Q = self.q_lin(query).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_lin(key).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_lin(value).view(bsz, seqlen, self.n_heads, self.d_head).transpose(1, 2)

        decay = F.softplus(self.log_decay).view(1, self.n_heads, 1, 1)
        kb = F.softplus(self.kc_boost).view(1, self.n_heads, 1, 1)
        scores = (
            torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(float(self.d_head))
            - decay * log_dist
            + kb * same_c.unsqueeze(1).to(query.dtype)
        )
        if same_q is not None and self.q_boost is not None:
            qb = F.softplus(self.q_boost).view(1, self.n_heads, 1, 1)
            scores = scores + qb * same_q.unsqueeze(1).to(query.dtype)

        mask = strict_past.view(1, 1, seqlen, seqlen)
        scores = scores.masked_fill(~mask, -1e9)
        attn = F.softmax(scores, dim=-1) * mask.to(scores.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(bsz, seqlen, self.d_mem)
        h = self.norm1(query + self.drop(self.o_lin(out)))
        return self.norm2(h + self.drop(self.ffn(h)))


class PowerLawKCBoostAttentionExpert(nn.Module):
    """Expert 3 (V3): Peer-Strength 2-Layer Power-Law Forgetting + Soft Same-KC/Q Boost + Causal Conv.

    Eliminates old E3's unseen-KC blindness by using soft learned same-KC and same-Q
    affinity bonuses over strictly causal (j < i) Power-Law log-recency attention,
    enriched with strictly causal multi-scale interaction convolutions (k=3, k=7) and
    Rasch + LowRankQ representations.
    """

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_mem: int = 64,
        q_rank: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.35,
        ctx_dim: int = CTX_DIM,
        q_reg: float = 3e-4,
        l2: float = 1e-5,
    ):
        super().__init__()
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.d_mem = int(d_mem)
        self.q_reg = float(q_reg)
        self.l2 = float(l2)
        self.drop = nn.Dropout(dropout)

        self.c_emb = nn.Embedding(self.n_question, self.d_mem)
        self.cr_emb = nn.Embedding(2 * self.n_question, self.d_mem)
        self.c_bias = nn.Embedding(self.n_question, 1)
        nn.init.zeros_(self.c_bias.weight)

        if self.n_pid > 0:
            self.diff_param = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.diff_param.weight)
            self.c_diff = nn.Embedding(self.n_question + 1, self.d_mem)
            self.r_diff = nn.Embedding(2, self.d_mem)
            self.q_low = nn.Embedding(self.n_pid + 1, q_rank)
            self.q_proj = nn.Linear(q_rank, self.d_mem, bias=False)
            nn.init.normal_(self.q_low.weight, std=0.05)
            self.q_bias = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.q_bias.weight)
        else:
            self.diff_param = None
            self.c_diff = None
            self.r_diff = None
            self.q_low = None
            self.q_proj = None
            self.q_bias = None

        # Strictly causal local interaction convolutions (applied to past interactions ending at j;
        # attended strictly at j < i -> zero current/future leakage!)
        self.conv3 = nn.Conv1d(self.d_mem, self.d_mem, kernel_size=3)
        self.conv7 = nn.Conv1d(self.d_mem, self.d_mem, kernel_size=7)
        self.conv_proj = nn.Linear(2 * self.d_mem, self.d_mem)
        self.val_norm = nn.LayerNorm(self.d_mem)

        self.blocks = nn.ModuleList(
            [_PowerLawCausalBlock(self.d_mem, n_heads, dropout, use_q_boost=(self.n_pid > 0)) for _ in range(int(n_layers))]
        )

        self.readout = nn.Sequential(
            nn.Linear(2 * self.d_mem + ctx_dim, 2 * self.d_mem),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_mem, self.d_mem),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_mem, 1),
        )
        self.ease_skip = nn.Linear(self.d_mem, 1)

    def forward(
        self,
        q_data: torch.Tensor,
        qa_target: torch.Tensor,
        pid_data: Optional[torch.Tensor],
        state_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = q_data.shape
        device = q_data.device

        cur_q = self.c_emb(q_data)
        ease = self.c_bias(q_data)
        reg = torch.zeros((), device=device, dtype=cur_q.dtype)
        if self.n_pid > 0 and pid_data is not None:
            d_cur = self.diff_param(pid_data)
            c_df = self.c_diff(q_data)
            ql = self.q_low(pid_data)
            cur_q = cur_q + d_cur * c_df + self.drop(self.q_proj(ql))
            qb = self.q_bias(pid_data)
            ease = ease + qb
            reg = (d_cur ** 2.0).sum() * self.l2 + (ql.pow(2).mean() + qb.pow(2).mean()) * self.q_reg
            inter = cur_q + self.cr_emb(q_data + qa_target * self.n_question) + d_cur * self.r_diff(qa_target)
        else:
            inter = cur_q + self.cr_emb(q_data + qa_target * self.n_question)

        # Causal left-padded convs on interaction sequence (position j sees <= j)
        inter_t = inter.transpose(1, 2)  # (B, D, L)
        c3 = F.gelu(self.conv3(F.pad(inter_t, (2, 0))))
        c7 = F.gelu(self.conv7(F.pad(inter_t, (6, 0))))
        conv_delta = self.conv_proj(torch.cat([c3, c7], dim=1).transpose(1, 2))
        val_seq = self.val_norm(inter + self.drop(conv_delta))

        strict_past = torch.ones((seqlen, seqlen), device=device, dtype=torch.bool).tril(diagonal=-1)
        idx = torch.arange(seqlen, device=device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()
        log_dist = torch.log1p(dist).view(1, 1, seqlen, seqlen)
        same_c = (q_data.unsqueeze(2) == q_data.unsqueeze(1)) & strict_past.unsqueeze(0)
        same_q = (
            (pid_data.unsqueeze(2) == pid_data.unsqueeze(1)) & strict_past.unsqueeze(0)
            if (self.n_pid > 0 and pid_data is not None)
            else None
        )

        # Strictly response-free query attends strictly over j < i past interaction keys/values
        h = cur_q
        for blk in self.blocks:
            h = blk(h, cur_q, val_seq, log_dist, same_c, same_q, strict_past)

        feat = torch.cat([h, cur_q, state_ctx.to(cur_q.dtype)], dim=-1)
        return self.readout(feat) + self.ease_skip(cur_q) + ease, reg


class PsychometricIRTExpert(nn.Module):
    """Expert 4 (V2): Zero-Noise Additive Psychometric IRT-Rasch Anchor Expert.

    Pure additive decomposition: smooth student ability(causal_stats) + concept
    mastery offset + additive question & concept ease. Structurally immune to
    single-step guess chasing and protects struggling/cold-start students.
    """

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        ctx_dim: int = CTX_DIM,
        d_hidden: int = 48,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.c_ease = nn.Embedding(self.n_question, 1)
        nn.init.zeros_(self.c_ease.weight)
        self.kc_slope = nn.Embedding(self.n_question, 4)
        nn.init.zeros_(self.kc_slope.weight)

        if self.n_pid > 0:
            self.q_ease = nn.Embedding(self.n_pid + 1, 1)
            nn.init.zeros_(self.q_ease.weight)
        else:
            self.q_ease = None

        self.theta_net = nn.Sequential(
            nn.Linear(2 * ctx_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(
        self,
        q_data: torch.Tensor,
        pid_data: Optional[torch.Tensor],
        state_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx_smooth = causal_ema(state_ctx, 0.25)
        theta = self.theta_net(torch.cat([state_ctx, ctx_smooth], dim=-1))

        # Concept-specific additive mastery modulation using strictly causal KC stats
        kc_feats = state_ctx[..., [7, 8, 9, 1]]  # kc_cnt, kc_acc, kc_recency, cum_acc
        kc_delta = (self.kc_slope(q_data) * kc_feats).sum(dim=-1, keepdim=True)
        ease = self.c_ease(q_data)
        reg = torch.zeros((), device=q_data.device, dtype=state_ctx.dtype)
        if self.q_ease is not None and pid_data is not None:
            qe = self.q_ease(pid_data)
            ease = ease + qe
            reg = qe.pow(2).mean() * 1e-4
        return theta + kc_delta + ease, reg


class CalibratedV2MoEGate(nn.Module):
    """Low-flicker, uncertainty- and regime-aware calibrated MoE router for V2.

    Compatible with pyKT ``model.out(concat_q)`` where ``concat_q`` packs
    ``[z_1, ..., z_M, state_ctx]``.
    """

    def __init__(
        self,
        num_experts: int = 4,
        ctx_dim: int = CTX_DIM,
        d_hidden: int = 48,
        traj_ema_alpha: float = 0.15,
        router_temp: float = 1.0,
        weight_floor: float = 0.05,
        detach_experts: bool = True,
        keep_expert_grad: bool = True,
        gate_mode: str = "full",
        gate_noise: float = 0.0,
    ):
        super().__init__()
        if gate_mode not in ("full", "traj_trust"):
            raise ValueError(f"Unsupported v2 gate_mode: {gate_mode!r}")
        self.num_experts = int(num_experts)
        self.ctx_dim = int(ctx_dim)
        self.traj_ema_alpha = float(traj_ema_alpha)
        self.router_temp = float(router_temp)
        self.weight_floor = float(weight_floor)
        self.detach_experts = bool(detach_experts)
        self.keep_expert_grad = bool(keep_expert_grad)
        self.gate_mode = gate_mode
        self.gate_noise = float(gate_noise)

        if self.gate_mode == "traj_trust":
            # Anti-overfit Trust-Region Trajectory Gate:
            # Consumes ONLY strictly causal smoothed trajectory ctx (13) +
            # local KC familiarity (5) + scale-free epistemic uncertainty std(z) (1).
            # Zero raw z_det input prevents gate overfitting to fast-memorizing experts!
            in_dim = ctx_dim + 5 + 1
        else:
            # Router inputs: smoothed trajectory ctx (13) + local familiarity (5)
            # + detached expert logits (M) + epistemic std (1) + |z_m - z_irt| (M)
            in_dim = ctx_dim + 5 + self.num_experts + 1 + self.num_experts
        self.router = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, self.num_experts),
        )
        # Initialize router near uniform for ultra-stable early training
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

        self.out_scale = nn.Parameter(torch.tensor(1.0))
        self.out_bias = nn.Parameter(torch.tensor(0.0))

        self.last_weights: Optional[torch.Tensor] = None
        self.last_expert_logits: Optional[torch.Tensor] = None
        self.last_bal_loss: Optional[torch.Tensor] = None
        self.last_z_loss: Optional[torch.Tensor] = None

    def forward(self, concat_q: torch.Tensor) -> torch.Tensor:
        m = self.num_experts
        z_stack = concat_q[..., :m]
        ctx = concat_q[..., m : m + self.ctx_dim]

        self.last_expert_logits = (
            z_stack if (self.training and self.keep_expert_grad) else z_stack.detach()
        )

        is_seq = concat_q.dim() == 3
        ctx_ema = causal_ema(ctx, self.traj_ema_alpha) if is_seq else ctx
        local_ctx = ctx[..., [7, 8, 9, 10, 12]]

        z_det = z_stack.detach()
        z_std = z_det.std(dim=-1, unbiased=False, keepdim=True)
        if self.gate_mode == "traj_trust":
            local_smooth = causal_ema(local_ctx, min(1.0, self.traj_ema_alpha * 2.0)) if is_seq else local_ctx
            z_std_smooth = causal_ema(z_std, min(1.0, self.traj_ema_alpha * 2.0)) if is_seq else z_std
            router_in = torch.cat([ctx_ema, local_smooth, z_std_smooth], dim=-1)
        else:
            z_anchor_gap = (z_det - z_det[..., -1:]).abs()
            router_in = torch.cat([ctx_ema, local_ctx, z_det, z_std, z_anchor_gap], dim=-1)

        raw_logits = self.router(router_in)
        if is_seq:
            raw_logits = causal_ema(raw_logits, self.traj_ema_alpha)

        scaled_logits = raw_logits / max(self.router_temp, 1e-4)
        probs = F.softmax(scaled_logits, dim=-1)
        bal_loss, z_loss = _compute_switch_aux_losses(scaled_logits, probs, top_k=0)
        self.last_bal_loss = bal_loss
        self.last_z_loss = z_loss

        floor = min(self.weight_floor, 0.9 / float(m))
        weights = (1.0 - m * floor) * probs + floor
        self.last_weights = weights.detach()

        z_for_mix = z_stack.detach() if (self.detach_experts and self.training) else z_stack
        if self.training and self.gate_noise > 0.0:
            z_for_mix = z_for_mix + torch.randn_like(z_for_mix) * self.gate_noise
        mixed = torch.sum(weights * z_for_mix, dim=-1, keepdim=True)
        return self.out_scale * mixed + self.out_bias


class AKTMoE(nn.Module):
    """Standalone Mixture-of-Experts AKT model (registered as ``akt_moe``)."""

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_model: int,
        n_blocks: int,
        dropout: float,
        d_ff: int = 256,
        kq_same: int = 1,
        final_fc_dim: int = 512,
        num_attn_heads: int = 8,
        separate_qa: bool = False,
        l2: float = 1e-5,
        emb_type: str = "qid",
        emb_path: str = "",
        pretrain_dim: int = 768,
        # --- MoE configuration ---
        moe_placement: str = "retriever",
        num_experts: int = 4,
        top_k: int = 0,
        use_shared_expert: bool = True,
        expert_d_ff: Optional[int] = None,
        routed_init_scale: float = 0.5,
        router_mode: str = "state",
        router_temp: float = 1.0,
        router_noise_std: float = 0.0,
        traj_ema_alpha: float = 0.25,
        balance_loss_weight: float = 0.01,
        z_loss_weight: float = 1e-4,
        use_decay_moe: bool = False,
        num_decay_experts: int = 4,
        head_moe_mode: str = "standard",
        head_num_mlp_experts: int = 2,
        head_aux_weight: float = 0.0,
        head_detach_experts: bool = False,
        head_mlp_width: Optional[int] = None,
        head_router_traj_only: bool = False,
        use_state_in_head: Optional[bool] = None,
        hist_r_drop: float = 0.0,
        # --- V2 Multi-Pathway Architectural MoE configuration ---
        moe_arch: str = "v1",
        use_q_lowrank: bool = False,
        q_rank: int = 16,
        v2_rec_dim: int = 96,
        v2_mem_dim: int = 64,
        v2_weight_floor: float = 0.05,
        v2_gate_detach: bool = True,
        v2_experts: str = "e1_e2_e3_e4",
        v2_fast_dropout: Optional[float] = None,
        v2_q_reg: float = 1e-4,
        v2_gate_mode: str = "full",
        v2_gate_noise: float = 0.0,
        v2_compact_e3: bool = False,
        v2_e1_std_readout: bool = False,
        v2_e2_mode: str = "basic",
        v2_e3_mode: str = "basic",
        **kwargs,
    ):
        super().__init__()
        if moe_arch not in ("v1", "v2_multipath"):
            raise ValueError(f"Unsupported moe_arch: {moe_arch!r}")
        if v2_experts not in ("e1_e2_e3_e4", "e1_e2_e3", "e1_e2"):
            raise ValueError(f"Unsupported v2_experts: {v2_experts!r}")
        if v2_e2_mode not in ("basic", "enhanced"):
            raise ValueError(f"Unsupported v2_e2_mode: {v2_e2_mode!r}")
        if v2_e3_mode not in ("basic", "powerlaw"):
            raise ValueError(f"Unsupported v2_e3_mode: {v2_e3_mode!r}")
        self.model_name = "akt_moe"
        self.model_type = self.model_name
        self.moe_arch = moe_arch
        self.v2_experts = v2_experts
        self.n_question = int(n_question)
        self.n_pid = int(n_pid)
        self.d_model = int(d_model)
        self.dropout = float(dropout)
        self.kq_same = int(kq_same)
        self.l2 = float(l2)
        self.separate_qa = bool(separate_qa)
        self.emb_type = emb_type

        self.moe_placement = moe_placement
        self.router_mode = router_mode
        self.balance_loss_weight = float(balance_loss_weight)
        self.z_loss_weight = float(z_loss_weight)
        self.use_decay_moe = bool(use_decay_moe)
        self.head_moe_mode = head_moe_mode
        self.head_aux_weight = float(head_aux_weight)
        self.hist_r_drop = float(hist_r_drop)
        self.use_q_lowrank = bool(use_q_lowrank)
        self.v2_gate_detach = bool(v2_gate_detach)

        if use_state_in_head is None:
            self.use_state_in_head = (
                self.moe_arch == "v2_multipath"
                or ((head_moe_mode != "standard") and (router_mode in ("state", "hierarchical")))
            )
        else:
            self.use_state_in_head = bool(use_state_in_head)

        self.needs_state_ctx = (
            self.moe_arch == "v2_multipath"
            or (moe_placement != "none" and router_mode in ("state", "hierarchical"))
            or (self.use_decay_moe and router_mode in ("state", "hierarchical"))
            or self.use_state_in_head
        )

        embed_l = self.d_model
        if self.n_pid > 0:
            self.difficult_param = nn.Embedding(self.n_pid + 1, 1)
            self.q_embed_diff = nn.Embedding(self.n_question + 1, embed_l)
            self.qa_embed_diff = nn.Embedding(2 * self.n_question + 1, embed_l)
            if self.use_q_lowrank:
                self.q_low_emb = nn.Embedding(self.n_pid + 1, int(q_rank))
                self.q_low_proj = nn.Linear(int(q_rank), embed_l, bias=False)
                nn.init.normal_(self.q_low_emb.weight, std=0.05)
                self.q_low_drop = nn.Dropout(self.dropout)
            else:
                self.q_low_emb = None
                self.q_low_proj = None
                self.q_low_drop = None
        else:
            self.q_low_emb = None
            self.q_low_proj = None
            self.q_low_drop = None

        if emb_type.startswith("qid"):
            self.q_embed = nn.Embedding(self.n_question, embed_l)
            if self.separate_qa:
                self.qa_embed = nn.Embedding(2 * self.n_question + 1, embed_l)
            else:
                self.qa_embed = nn.Embedding(2, embed_l)

        moe_kwargs = {
            "num_experts": num_experts,
            "top_k": top_k,
            "use_shared_expert": use_shared_expert,
            "expert_d_ff": expert_d_ff,
            "routed_init_scale": routed_init_scale,
            "router_mode": router_mode,
            "ctx_dim": CTX_DIM,
            "router_temp": router_temp,
            "router_noise_std": router_noise_std,
            "traj_ema_alpha": traj_ema_alpha,
            "num_decay_experts": num_decay_experts,
        }
        self.model = MoEArchitecture(
            n_question=self.n_question,
            n_blocks=n_blocks,
            d_model=self.d_model,
            d_feature=self.d_model // num_attn_heads,
            d_ff=d_ff,
            n_heads=num_attn_heads,
            dropout=self.dropout,
            kq_same=self.kq_same,
            emb_type=self.emb_type,
            moe_placement=moe_placement,
            use_decay_moe=self.use_decay_moe,
            moe_kwargs=moe_kwargs,
        )

        if self.moe_arch == "v2_multipath":
            fast_drop = float(v2_fast_dropout) if v2_fast_dropout is not None else self.dropout
            # Expert 1 readout (AKT-Attn + Hier FFN-MoE)
            if v2_e1_std_readout:
                self.e1_readout = nn.Sequential(
                    nn.Linear(self.d_model + embed_l, final_fc_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(final_fc_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(256, 1),
                )
            else:
                self.e1_readout = nn.Sequential(
                    nn.Linear(self.d_model + embed_l, max(128, final_fc_dim // 2)),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(max(128, final_fc_dim // 2), 128),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(128, 1),
                )
            self.e1_ease_skip = nn.Linear(embed_l, 1)
            # Independent Orthogonal Sequence & Psychometric Experts
            if v2_e2_mode == "enhanced":
                self.e2_recurrent = EnhancedDualRecurrentExpert(
                    n_question=self.n_question,
                    n_pid=self.n_pid,
                    d_rec=int(v2_rec_dim),
                    q_rank=int(q_rank),
                    dropout=fast_drop,
                    q_reg=float(v2_q_reg),
                    l2=self.l2,
                )
            else:
                self.e2_recurrent = DualRecurrentExpert(
                    n_question=self.n_question,
                    n_pid=self.n_pid,
                    d_rec=int(v2_rec_dim),
                    q_rank=int(q_rank),
                    dropout=fast_drop,
                    q_reg=float(v2_q_reg),
                )
            if self.v2_experts in ("e1_e2_e3_e4", "e1_e2_e3"):
                if v2_e3_mode == "powerlaw":
                    self.e3_kc_mem = PowerLawKCBoostAttentionExpert(
                        n_question=self.n_question,
                        n_pid=self.n_pid,
                        d_mem=int(v2_mem_dim),
                        q_rank=int(q_rank),
                        n_heads=min(4, max(1, int(v2_mem_dim) // 16)),
                        n_layers=2,
                        dropout=fast_drop,
                        ctx_dim=CTX_DIM,
                        q_reg=float(v2_q_reg),
                        l2=self.l2,
                    )
                else:
                    self.e3_kc_mem = KCMemoryConvExpert(
                        n_question=self.n_question,
                        n_pid=self.n_pid,
                        d_mem=int(v2_mem_dim),
                        q_rank=int(q_rank),
                        n_heads=min(4, max(1, int(v2_mem_dim) // 16)),
                        dropout=fast_drop,
                        ctx_dim=CTX_DIM,
                        q_reg=float(v2_q_reg),
                        compact_readout=bool(v2_compact_e3),
                    )
            else:
                self.e3_kc_mem = None
            if self.v2_experts == "e1_e2_e3_e4":
                self.e4_irt = PsychometricIRTExpert(
                    n_question=self.n_question,
                    n_pid=self.n_pid,
                    ctx_dim=CTX_DIM,
                    d_hidden=48,
                    dropout=min(0.2, self.dropout),
                )
            else:
                self.e4_irt = None
            n_v2_experts = 2 + int(self.e3_kc_mem is not None) + int(self.e4_irt is not None)
            self.out = CalibratedV2MoEGate(
                num_experts=n_v2_experts,
                ctx_dim=CTX_DIM,
                d_hidden=48,
                traj_ema_alpha=traj_ema_alpha,
                router_temp=router_temp,
                weight_floor=v2_weight_floor,
                detach_experts=self.v2_gate_detach,
                keep_expert_grad=(self.head_aux_weight > 0.0 or self.v2_gate_detach),
                gate_mode=v2_gate_mode,
                gate_noise=v2_gate_noise,
            )
        elif head_moe_mode == "standard":
            self.e1_readout = None
            self.e1_ease_skip = None
            self.e2_recurrent = None
            self.e3_kc_mem = None
            self.e4_irt = None
            self.out = nn.Sequential(
                nn.Linear(self.d_model + embed_l, final_fc_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(final_fc_dim, 256),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(256, 1),
            )
        else:
            self.e1_readout = None
            self.e1_ease_skip = None
            self.e2_recurrent = None
            self.e3_kc_mem = None
            self.e4_irt = None
            self.out = MoEPredictionHead(
                d_model=self.d_model,
                final_fc_dim=final_fc_dim,
                dropout=self.dropout,
                mode=head_moe_mode,
                num_mlp_experts=head_num_mlp_experts,
                use_state_ctx=self.use_state_in_head,
                ctx_dim=CTX_DIM,
                router_mode=router_mode,
                router_temp=router_temp,
                traj_ema_alpha=traj_ema_alpha,
                detach_experts=head_detach_experts,
                mlp_width=head_mlp_width,
                keep_expert_grad=(self.head_aux_weight > 0.0),
                head_router_traj_only=head_router_traj_only,
            )

        self._num_moe_modules = max(
            1,
            sum(
                int(blk.use_ffn_moe) + int(blk.masked_attn_head.use_decay_moe)
                for blk in list(self.model.blocks_1) + list(self.model.blocks_2)
            )
            + int(isinstance(self.out, (MoEPredictionHead, CalibratedV2MoEGate))),
        )
        self._last_aux_breakdown: Dict[str, float] = {}
        self.reset()

    def reset(self):
        if self.n_pid > 0:
            torch.nn.init.constant_(self.difficult_param.weight, 0.0)

    def base_emb(self, q_data: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_embed_data = self.q_embed(q_data)
        if self.separate_qa:
            qa_data = q_data + self.n_question * target
            qa_embed_data = self.qa_embed(qa_data)
        else:
            qa_embed_data = self.qa_embed(target) + q_embed_data
        return q_embed_data, qa_embed_data

    def forward(
        self,
        q_data: torch.Tensor,
        target: torch.Tensor,
        pid_data: Optional[torch.Tensor] = None,
        qtest: bool = False,
    ):
        # Optional training-only past-response perturbation in QA encoder inputs
        qa_target = target
        if self.training and self.hist_r_drop > 0.0:
            flip_mask = torch.rand_like(target.float()) < self.hist_r_drop
            qa_target = torch.where(flip_mask, 1 - target, target)

        q_embed_data, qa_embed_data = self.base_emb(q_data, qa_target)

        pid_embed_data = None
        if self.n_pid > 0:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = self.difficult_param(pid_data)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data

            qa_embed_diff_data = self.qa_embed_diff(qa_target)
            if self.separate_qa:
                qa_embed_data = qa_embed_data + pid_embed_data * qa_embed_diff_data
            else:
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data + q_embed_diff_data)
            c_reg_loss = (pid_embed_data ** 2.0).sum() * self.l2
            if self.q_low_emb is not None and pid_data is not None:
                ql = self.q_low_emb(pid_data)
                q_res = self.q_low_drop(self.q_low_proj(ql))
                q_embed_data = q_embed_data + q_res
                qa_embed_data = qa_embed_data + q_res
                c_reg_loss = c_reg_loss + ql.pow(2).mean() * 1e-4
        else:
            c_reg_loss = torch.zeros((), device=q_data.device, dtype=q_embed_data.dtype)

        state_ctx = None
        state_ctx_clean = None
        if self.needs_state_ctx:
            state_ctx = compute_causal_trajectory_context(
                q_data=q_data,
                target=qa_target,
                pid_data=pid_data if self.n_pid > 0 else None,
                pid_embed_data=pid_embed_data,
            )
            if self.moe_arch == "v2_multipath":
                state_ctx_clean = (
                    compute_causal_trajectory_context(
                        q_data=q_data,
                        target=target,
                        pid_data=pid_data if self.n_pid > 0 else None,
                        pid_embed_data=pid_embed_data,
                    )
                    if (self.training and self.hist_r_drop > 0.0)
                    else state_ctx
                )

        d_output, bal_loss, z_loss = self.model(
            q_embed_data, qa_embed_data, pid_embed_data, state_ctx=state_ctx
        )

        if self.moe_arch == "v2_multipath":
            z_list = []
            z1 = self.e1_readout(torch.cat([d_output, q_embed_data], dim=-1)) + self.e1_ease_skip(q_embed_data)
            z_list.append(z1)
            z2, reg2 = self.e2_recurrent(q_data, qa_target, pid_data if self.n_pid > 0 else None)
            z_list.append(z2)
            c_reg_loss = c_reg_loss + reg2
            if self.e3_kc_mem is not None:
                z3, reg3 = self.e3_kc_mem(q_data, qa_target, pid_data if self.n_pid > 0 else None, state_ctx)
                z_list.append(z3)
                c_reg_loss = c_reg_loss + reg3
            if self.e4_irt is not None:
                z4, reg4 = self.e4_irt(q_data, pid_data if self.n_pid > 0 else None, state_ctx_clean)
                z_list.append(z4)
                c_reg_loss = c_reg_loss + reg4
            live_z = torch.cat(z_list, dim=-1)
            gate_z = live_z.detach() if (self.training and self.v2_gate_detach) else live_z
            concat_q = torch.cat([gate_z, state_ctx_clean.to(z1.dtype)], dim=-1)
            output = self.out(concat_q).squeeze(-1)
            if self.training and self.out.keep_expert_grad:
                self.out.last_expert_logits = live_z
        else:
            if self.use_state_in_head and state_ctx is not None:
                concat_q = torch.cat([d_output, q_embed_data, state_ctx.to(d_output.dtype)], dim=-1)
            else:
                concat_q = torch.cat([d_output, q_embed_data], dim=-1)
            output = self.out(concat_q).squeeze(-1)

        if isinstance(self.out, (MoEPredictionHead, CalibratedV2MoEGate)):
            if self.out.last_bal_loss is not None:
                bal_loss = bal_loss + self.out.last_bal_loss
            if self.out.last_z_loss is not None:
                z_loss = z_loss + self.out.last_z_loss

        bal_loss = bal_loss / float(self._num_moe_modules)
        z_loss = z_loss / float(self._num_moe_modules)
        moe_aux_loss = self.balance_loss_weight * bal_loss + self.z_loss_weight * z_loss
        total_reg_loss = c_reg_loss + moe_aux_loss
        self._last_aux_breakdown = {
            "rasch_l2": float(c_reg_loss.detach().item()) if isinstance(c_reg_loss, torch.Tensor) else float(c_reg_loss),
            "balance_loss": float(bal_loss.detach().item()),
            "z_loss": float(z_loss.detach().item()),
        }

        preds = torch.sigmoid(output)
        if not qtest:
            return preds, total_reg_loss
        return preds, total_reg_loss, concat_q

    def compute_head_expert_aux_loss(
        self, rshft: torch.Tensor, sm: torch.Tensor
    ) -> torch.Tensor:
        """Per-expert auxiliary BCE loss on valid shifted positions."""
        is_v2_detached = self.moe_arch == "v2_multipath" and self.v2_gate_detach
        eff_weight = self.head_aux_weight if self.head_aux_weight > 0.0 else (1.0 if is_v2_detached else 0.0)
        if (
            eff_weight <= 0.0
            or not isinstance(self.out, (MoEPredictionHead, CalibratedV2MoEGate))
            or self.out.last_expert_logits is None
        ):
            return torch.zeros((), device=rshft.device, dtype=torch.float32)

        # last_expert_logits has shape (B, L, M); align to shifted targets (:, 1:)
        logits_shft = self.out.last_expert_logits[:, 1:, :]  # (B, L-1, M)
        mask = sm.bool()
        if not mask.any():
            return torch.zeros((), device=rshft.device, dtype=torch.float32)
        valid_logits = logits_shft[mask]  # (N_valid, M)
        valid_targets = rshft[mask].to(dtype=valid_logits.dtype).unsqueeze(-1).expand_as(valid_logits)
        # For gradient-isolated V2 multi-pathway experts, sum per-expert BCE so
        # each independent pathway receives full unit (1.0) BCE gradient!
        if is_v2_detached:
            per_exp = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, reduction="none").mean(dim=0)
            return eff_weight * per_exp.sum()
        per_expert_bce = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, reduction="mean")
        return eff_weight * per_expert_bce

    def get_moe_diagnostics(self) -> Dict[str, Any]:
        """Collect latest routing weights from FFN, Decay, and Prediction-Head MoEs."""
        ffn_weights = []
        decay_weights = []
        for blk in list(self.model.blocks_1) + list(self.model.blocks_2):
            if blk.use_ffn_moe and blk.ffn_moe is not None and blk.ffn_moe.last_weights is not None:
                ffn_weights.append(blk.ffn_moe.last_weights)
            if blk.masked_attn_head.use_decay_moe and blk.masked_attn_head.last_decay_weights is not None:
                decay_weights.append(blk.masked_attn_head.last_decay_weights)
        head_weights = (
            self.out.last_weights
            if isinstance(self.out, (MoEPredictionHead, CalibratedV2MoEGate)) and self.out.last_weights is not None
            else None
        )
        return {
            "ffn_weights": ffn_weights,
            "decay_weights": decay_weights,
            "head_weights": head_weights,
            "aux_breakdown": dict(self._last_aux_breakdown),
        }

    def get_optimizer_param_groups(
        self,
        lr: float,
        weight_decay: float = 0.0,
        v2_fast_lr_mult: float = 1.0,
        v2_gate_lr_mult: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """Build standard PyTorch optimizer parameter groups for synchronized V2 convergence."""
        if self.moe_arch != "v2_multipath" or (
            abs(v2_fast_lr_mult - 1.0) < 1e-8 and abs(v2_gate_lr_mult - 1.0) < 1e-8
        ):
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": lr, "weight_decay": weight_decay}]

        fast_ids = set()
        for mod in (self.e2_recurrent, self.e3_kc_mem, self.e4_irt):
            if mod is not None:
                for p in mod.parameters():
                    fast_ids.add(id(p))
        gate_ids = {id(p) for p in self.out.parameters()}

        e1_params, fast_params, gate_params = [], [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in fast_ids:
                fast_params.append(p)
            elif pid in gate_ids:
                gate_params.append(p)
            else:
                e1_params.append(p)

        groups = []
        if e1_params:
            groups.append({"params": e1_params, "lr": float(lr), "weight_decay": weight_decay})
        if fast_params:
            groups.append({"params": fast_params, "lr": float(lr) * float(v2_fast_lr_mult), "weight_decay": weight_decay})
        if gate_params:
            groups.append({"params": gate_params, "lr": float(lr) * float(v2_gate_lr_mult), "weight_decay": weight_decay})
        return groups
