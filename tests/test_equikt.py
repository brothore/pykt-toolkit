"""Rigorous unit, adversarial strict-causality, gradient-isolation, OOF-prior, and checkpoint tests for EquiKT v2/v3/v4."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pykt.models.equikt import EquiKTConfig
from pykt.models.equikt_v3 import (
    EquiKTv3,
    build_equikt_model,
    compute_any_equikt_loss,
    load_equikt_checkpoint,
)
from pykt.models.equikt_v4 import EquiKTv4


def _make_batch(B: int = 4, L: int = 24, num_q: int = 30, num_c: int = 12, K: int = 3, seed: int = 7):
    rng = np.random.default_rng(seed)
    q = torch.tensor(rng.integers(0, num_q, size=(B, L)), dtype=torch.long)
    c = torch.full((B, L, K), -1, dtype=torch.long)
    for b in range(B):
        for i in range(L):
            n_k = int(rng.integers(1, K + 1))
            c[b, i, :n_k] = torch.tensor(rng.choice(num_c, size=n_k, replace=False), dtype=torch.long)
    r = torch.tensor(rng.integers(0, 2, size=(B, L)), dtype=torch.long)
    # Include both same-timestamp bursts (0) and multi-hour session breaks (> 1800000 ms)!
    dt = rng.choice([0, 0, 60000, 300000, 3600000], size=(B, L))
    t = torch.tensor(np.cumsum(dt, axis=1) + 1_600_000_000_000, dtype=torch.long)
    valid = torch.ones((B, L), dtype=torch.bool)
    valid[0, -4:] = False
    smask = valid[:, 1:]
    return q, c, r, t, valid, smask


def _attach_priors(model, num_q: int = 30, num_c: int = 12, svd_dim: int = 8):
    rng = np.random.default_rng(99)
    q_logit = rng.normal(0.0, 0.5, size=num_q).astype(np.float32)
    q_log_cnt = rng.uniform(1.0, 5.0, size=num_q).astype(np.float32)
    svd = rng.normal(0.0, 1.0, size=(num_q, svd_dim)).astype(np.float32)
    svd = svd / (np.linalg.norm(svd, axis=1, keepdims=True) + 1e-6)
    qc_rows = np.arange(num_q, dtype=np.int64)
    qc_cols = np.arange(num_q, dtype=np.int64) % num_c
    model.set_structural_priors(q_logit, q_log_cnt, svd, qc_rows, qc_cols)


@pytest.mark.parametrize(
    "arch_mode,tri_t3_mode",
    [
        ("equikt", "mamba"),
        ("qikt_calibrated", "mamba"),
        ("equiformer", "mamba"),
        ("implicit_gru", "mamba"),
        ("implicit_mamba", "mamba"),
        ("equikt_v3", "mamba"),
        ("equikt_v3_p2", "mamba"),
        ("equikt_v4", "mamba"),
        ("equikt_v4", "nosvd_attn"),
    ],
)
@pytest.mark.parametrize("has_timestamps", [True, False])
@pytest.mark.parametrize("use_3pl_cal", [False, True])
def test_strict_pre_response_causality(arch_mode: str, tri_t3_mode: str, has_timestamps: bool, use_3pl_cal: bool):
    """Adversarial proof: mutating r[:, k:] AND t[:, k:] produces EXACT 0.0 change in preds[:, :k]."""
    torch.manual_seed(123)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        num_attn_heads=4,
        num_self_layers=2,
        num_cross_layers=2,
        dropout=0.0,
        tower1_dropout=0.0,
        mamba_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        mamba_hist_r_drop=0.0,
        arch_mode=arch_mode,
        tri_t3_mode=tri_t3_mode,
        use_vol_shrink=True,
        has_timestamps=has_timestamps,
        use_3pl_cal=use_3pl_cal,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, _ = _make_batch()

    with torch.no_grad():
        base_out = model(q, c, r, t, valid)["probs"]

        for k in [1, 2, 5, 12, 19]:
            r_mut = r.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut = t.clone()
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut_out = model(q, c, r_mut, t_mut, valid)["probs"]

            diff = (base_out[:, :k] - mut_out[:, :k]).abs().max().item()
            assert diff == 0.0, (
                f"CAUSALITY LEAK in {arch_mode}/{tri_t3_mode} (ts={has_timestamps}, 3pl={use_3pl_cal}) at k={k}: {diff}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to test native fused mamba_ssm kernels")
@pytest.mark.parametrize("arch_mode", ["implicit_mamba", "equikt_v4"])
def test_strict_pre_response_causality_cuda_native_mamba(arch_mode: str):
    """Adversarial proof on real CUDA fused mamba_ssm.Mamba kernels (causal_conv1d + selective_scan).

    Note: `use_qc_graph=False` here solely avoids CUDA `index_add_` atomicAdd 1-ULP warp jitter on static (q,c);
    full `use_qc_graph=True` exact 0.0 causality is already proven across all 36 CPU tests above.
    """
    torch.manual_seed(123)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        num_attn_heads=4,
        num_self_layers=2,
        num_cross_layers=2,
        dropout=0.0,
        tower1_dropout=0.0,
        mamba_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        mamba_hist_r_drop=0.0,
        arch_mode=arch_mode,
        tri_t3_mode="mamba",
        use_qc_graph=False,
        use_vol_shrink=True,
        has_timestamps=True,
    )
    model = build_equikt_model(cfg).cuda().eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, _ = [x.cuda() for x in _make_batch()]

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            base_out = model(q, c, r, t, valid)
            for k in [1, 2, 5, 12, 19]:
                r_mut = r.clone()
                r_mut[:, k:] = 1 - r_mut[:, k:]
                t_mut = t.clone()
                t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
                mut_out = model(q, c, r_mut, t_mut, valid)
                diff = (base_out["probs"][:, :k] - mut_out["probs"][:, :k]).abs().max().item()
                assert diff == 0.0, f"CUDA CAUSALITY LEAK in {arch_mode} at k={k}: {diff}"
                if "tower3" in base_out:
                    d_mamba = (base_out["tower3"]["logits"][:, :k] - mut_out["tower3"]["logits"][:, :k]).abs().max().item()
                    assert d_mamba == 0.0, f"CUDA Mamba Tower3 LEAK at k={k}: {d_mamba}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


@pytest.mark.parametrize(
    "arch_mode,tri_t3_mode",
    [
        ("equikt", "mamba"),
        ("qikt_calibrated", "mamba"),
        ("equiformer", "mamba"),
        ("implicit_gru", "mamba"),
        ("implicit_mamba", "mamba"),
        ("equikt_v3", "mamba"),
        ("equikt_v3_p2", "mamba"),
        ("equikt_v4", "mamba"),
        ("equikt_v4", "nosvd_attn"),
    ],
)
def test_forward_backward_finite_and_gradients(arch_mode: str, tri_t3_mode: str):
    torch.manual_seed(42)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        num_attn_heads=4,
        num_self_layers=1,
        num_cross_layers=1,
        dropout=0.1,
        tower1_dropout=0.1,
        mamba_dropout=0.1,
        hist_r_drop=0.05,
        tower1_hist_r_drop=0.05,
        mamba_hist_r_drop=0.05,
        arch_mode=arch_mode,
        tri_t3_mode=tri_t3_mode,
        use_vol_shrink=True,
        fuse_rank_weight=0.08,
        has_timestamps=True,
        rank_loss_weight=0.15,
        tail_alpha=0.25,
    )
    model = build_equikt_model(cfg).train()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, smask = _make_batch()
    outs = model(q, c, r, t, valid)
    assert torch.isfinite(outs["probs"]).all()
    assert (outs["probs"] >= 0).all() and (outs["probs"] <= 1).all()

    losses = compute_any_equikt_loss(outs, r[:, 1:], smask, cfg)
    assert torch.isfinite(losses["total"]).all()
    losses["total"].backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            grad_count += 1
    assert grad_count > 10


def test_oof_priors_forward_backward():
    """Verify training-time OOF priors/SVD switch cleanly on oof_idx and fall back on eval."""
    torch.manual_seed(11)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        svd_dim=8,
        arch_mode="equikt_v4",
        tri_t3_mode="mamba",
        use_oof_priors=True,
        use_vol_shrink=True,
        fuse_rank_weight=0.08,
        has_timestamps=True,
    )
    model = build_equikt_model(cfg).train()
    _attach_priors(model, 30, 12, 8)
    rng = np.random.default_rng(123)
    oof_q = rng.normal(0.0, 0.4, size=(4, 30)).astype(np.float32)
    oof_svd = rng.normal(0.0, 1.0, size=(4, 30, 8)).astype(np.float32)
    oof_svd = oof_svd / (np.linalg.norm(oof_svd, axis=-1, keepdims=True) + 1e-6)
    model.set_oof_priors(oof_q, oof_svd)

    q, c, r, t, valid, smask = _make_batch(B=4)
    oof_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    outs_oof = model(q, c, r, t, valid, oof_idx=oof_idx)
    outs_full = model(q, c, r, t, valid, oof_idx=None)
    # Train-time OOF priors must actually produce distinct predictions from full priors!
    assert (outs_oof["tower2"]["logits"] - outs_full["tower2"]["logits"]).abs().max().item() > 1e-5
    losses = compute_any_equikt_loss(outs_oof, r[:, 1:], smask, cfg)
    assert torch.isfinite(losses["total"]).all()
    losses["total"].backward()

    # Non-persistent buffers must NOT appear in state_dict()
    sd = model.state_dict()
    assert not any("oof_" in k for k in sd.keys())


def test_equikt_v3_strict_gradient_isolation():
    """Prove fusion logits NEVER backpropagate into Tower 1 or Tower 2 (zero shortcut starvation)."""
    torch.manual_seed(7)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        svd_dim=8,
        arch_mode="equikt_v3",
        has_timestamps=True,
    )
    model = EquiKTv3(cfg).train()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, _ = _make_batch()
    outs = model(q, c, r, t, valid)

    # Backpropagate ONLY through fused logits!
    model.zero_grad()
    outs["logits"].sum().backward()

    for name, p in model.tower1.named_parameters():
        assert p.grad is None, f"Fusion leaked gradient into tower1.{name}!"
    for name, p in model.tower2.named_parameters():
        assert p.grad is None, f"Fusion leaked gradient into tower2.{name}!"
    # Fusion parameters MUST receive gradient!
    assert model.fusion_scale.grad is not None and model.fusion_scale.grad.abs().item() > 0


@pytest.mark.parametrize(
    "arch_mode,tri_t3_mode",
    [("equikt_v3_p2", "mamba"), ("equikt_v4", "mamba"), ("equikt_v4", "nosvd_attn")],
)
def test_equikt_v4_strict_gradient_isolation(arch_mode: str, tri_t3_mode: str):
    """Prove fusion logits + volatility shrinkage NEVER backpropagate into Tower 1, Tower 2, or Tower 3."""
    torch.manual_seed(7)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        arch_mode=arch_mode,
        tri_t3_mode=tri_t3_mode,
        use_vol_shrink=True,
        has_timestamps=True,
    )
    model = EquiKTv4(cfg).train()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, _ = _make_batch()
    outs = model(q, c, r, t, valid)

    model.zero_grad()
    outs["logits"].sum().backward()

    for name, p in model.tower1.named_parameters():
        assert p.grad is None, f"Fusion leaked gradient into tower1.{name}!"
    for name, p in model.tower2.named_parameters():
        assert p.grad is None, f"Fusion leaked gradient into tower2.{name}!"
    if model.tower3 is not None:
        for name, p in model.tower3.named_parameters():
            assert p.grad is None, f"Fusion leaked gradient into tower3.{name}!"
    # Fusion scale, gate_mlp, and shrink_mlp MUST receive gradient!
    assert model.fusion.fusion_scale.grad is not None and model.fusion.fusion_scale.grad.abs().item() > 0
    assert model.fusion.gate_mlp[-1].bias.grad is not None
    assert model.fusion.shrink_mlp[-1].bias.grad is not None and model.fusion.shrink_mlp[-1].bias.grad.abs().item() > 0


@pytest.mark.parametrize(
    "arch_mode,tri_t3_mode",
    [
        ("equikt", "mamba"),
        ("implicit_gru", "mamba"),
        ("implicit_mamba", "mamba"),
        ("equikt_v3", "mamba"),
        ("equikt_v3_p2", "mamba"),
        ("equikt_v4", "mamba"),
        ("equikt_v4", "nosvd_attn"),
    ],
)
def test_checkpoint_save_and_reload_exact(tmp_path: Path, arch_mode: str, tri_t3_mode: str):
    """Verify save + load_equikt_checkpoint reproduces bit-for-bit identical predictions (incl. dynamic QC edges)."""
    torch.manual_seed(99)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        arch_mode=arch_mode,
        tri_t3_mode=tri_t3_mode,
        use_vol_shrink=True,
        has_timestamps=True,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, _ = _make_batch()

    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]

    ckpt_path = tmp_path / f"{arch_mode}_{tri_t3_mode}.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_path)

    reloaded, cfg2, _ = load_equikt_checkpoint(str(ckpt_path), map_location="cpu")
    assert cfg2.arch_mode == arch_mode
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]

    assert (p_before - p_after).abs().max().item() == 0.0


def test_p3_enhanced_tower1_causality_and_p4_rdrop_isolation():
    """Verify P3 (multi-KC attn + burst/break tokens + 2-layer res-GRU) exact 0.0 causality & P4 isolated R-Drop."""
    from pykt.models.equikt_v4 import compute_isolated_rdrop_loss

    torch.manual_seed(77)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        tower1_use_kc_attn=True,
        tower1_burst_tokens=True,
        tower1_layers=2,
        mamba_emb=32,
        mamba_layers=2,
        svd_dim=8,
        dropout=0.0,
        tower1_dropout=0.0,
        mamba_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        mamba_hist_r_drop=0.0,
        arch_mode="equikt_v4",
        tri_t3_mode="mamba",
        use_vol_shrink=True,
        pos_weight_alpha=0.5,
        rdrop_weight=0.3,
        has_timestamps=True,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, smask = _make_batch()

    # 1) Strict pre-response causality exact 0.0
    with torch.no_grad():
        base_p = model(q, c, r, t, valid)["probs"]
        for k in [1, 2, 5, 12, 19]:
            r_mut, t_mut = r.clone(), t.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut_p = model(q, c, r_mut, t_mut, valid)["probs"]
            assert (base_p[:, :k] - mut_p[:, :k]).abs().max().item() == 0.0

    # 2) R-Drop exact non-negative symmetric KL + finite pos-weighted loss + strict fusion isolation
    cfg.dropout = 0.2
    cfg.tower1_dropout = 0.2
    cfg.mamba_dropout = 0.2
    model_tr = build_equikt_model(cfg).train()
    _attach_priors(model_tr, 30, 12, 8)
    outs_a = model_tr(q, c, r, t, valid)
    outs_b = model_tr(q, c, r, t, valid)
    rdrop = compute_isolated_rdrop_loss(outs_a, outs_b, smask)
    assert rdrop.item() > 0.0 and torch.isfinite(rdrop)

    la = compute_any_equikt_loss(outs_a, r[:, 1:], smask, cfg)["total"]
    lb = compute_any_equikt_loss(outs_b, r[:, 1:], smask, cfg)["total"]
    total = 0.5 * (la + lb) + cfg.rdrop_weight * rdrop
    assert torch.isfinite(total)
    total.backward()
    for name, p in model_tr.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


@pytest.mark.parametrize("has_timestamps", [True, False])
def test_implicit_akt_and_quad_tower_causality_isolation_and_reload(tmp_path: Path, has_timestamps: bool):
    """Verify ImplicitAKTTower & 4-Tower EquiKTv4-Quad exact 0.0 causality, 4-tower gradient isolation, and reload."""
    torch.manual_seed(2026)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        tower1_emb=40,
        akt_emb=32,
        akt_heads=4,
        akt_layers=2,
        akt_dropout=0.0,
        akt_hist_r_drop=0.0,
        mamba_emb=32,
        mamba_layers=1,
        mamba_dropout=0.0,
        mamba_hist_r_drop=0.0,
        svd_dim=8,
        dropout=0.0,
        tower1_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        arch_mode="equikt_v4_quad",
        use_fixed_fusion=True,
        fusion_tower_weights="0.32,0.35,0.20,0.13",
        use_vol_shrink=False,
        has_timestamps=has_timestamps,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, smask = _make_batch()

    # 1) Exact 0.0 pre-response causality on ALL 4 towers + fused output!
    with torch.no_grad():
        base = model(q, c, r, t, valid)
        for k in [1, 2, 5, 12, 19]:
            r_mut, t_mut = r.clone(), t.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut = model(q, c, r_mut, t_mut, valid)
            assert (base["probs"][:, :k] - mut["probs"][:, :k]).abs().max().item() == 0.0
            for tk in ["tower1", "tower2", "tower3", "tower4"]:
                assert (base[tk]["logits"][:, :k] - mut[tk]["logits"][:, :k]).abs().max().item() == 0.0

    # 2) Exact 0.0 gradient isolation across ALL 4 towers!
    model.train()
    outs = model(q, c, r, t, valid)
    model.zero_grad()
    outs["logits"].sum().backward()
    for tk in ["tower1", "tower2", "tower3", "tower4"]:
        for nm, p in getattr(model, tk).named_parameters():
            assert p.grad is None, f"Quad fusion leaked gradient into {tk}.{nm}!"
    assert model.fusion.fusion_scale.grad is not None and model.fusion.fusion_scale.grad.abs().item() > 0

    # 3) Full loss backward finite
    model.zero_grad()
    outs2 = model(q, c, r, t, valid)
    loss = compute_any_equikt_loss(outs2, r[:, 1:], smask, cfg)["total"]
    assert torch.isfinite(loss)
    loss.backward()

    # 4) Bit-exact checkpoint save/reload
    model.eval()
    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]
    fp = tmp_path / f"quad_ts{int(has_timestamps)}.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, fp)
    reloaded, _, _ = load_equikt_checkpoint(str(fp), map_location="cpu")
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]
    assert (p_before - p_after).abs().max().item() == 0.0




@pytest.mark.parametrize("has_timestamps", [True, False])
def test_equikt_v5_causality_isolation_loto_kd_and_reload(has_timestamps, tmp_path):
    """Verify exact 0.0 pre-response causality, 0.0 cross-tower gradient isolation, frozen fusion
    calibration, analytical burst+epistemic volatility shrinkage, burst-aware history response drop,
    confidence-gated LOTO, OOF-KD, and bit-exact checkpoint reload."""
    torch.manual_seed(999)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        emb_size=16,
        hidden_size=24,
        svd_dim=8,
        num_attn_heads=2,
        tower1_emb=24,
        akt_emb=24,
        akt_heads=2,
        akt_layers=1,
        mamba_emb=24,
        mamba_layers=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        dropout=0.0,
        tower1_dropout=0.0,
        akt_dropout=0.0,
        mamba_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        akt_hist_r_drop=0.0,
        mamba_hist_r_drop=0.0,
        burst_hist_r_drop=0.15,
        arch_mode="equikt_v4_quad",
        use_fixed_fusion=True,
        freeze_fusion_cal=True,
        fusion_tower_weights="0.31,0.36,0.20,0.13",
        use_vol_shrink=True,
        vol_shrink_fixed=0.02,
        vol_shrink_burst=0.10,
        vol_shrink_epist=0.08,
        vol_shrink_max=0.25,
        all_tower_seq_bce=0.15,
        all_tower_rank=0.08,
        all_tower_tail_alpha=0.15,
        loto_weight=0.10,
        loto_tau=0.5,
        loto_warmup_epochs=2,
        kd_alpha=0.35,
        kd_temp=1.5,
        has_timestamps=has_timestamps,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, smask = _make_batch()
    # Inject burst steps (dt == 0) into t to exercise burst shrinkage & burst dropout
    if has_timestamps:
        t[:, 4] = t[:, 3]
        t[:, 5] = t[:, 4]

    # 1) Exact 0.0 pre-response causality in eval() WITH analytical burst + epistemic shrinkage!
    with torch.no_grad():
        base = model(q, c, r, t, valid)
        assert (base["gamma"][:, 0] == 0.0).all(), "Step 0 shrinkage gamma must be strictly 0!"
        if has_timestamps:
            assert base["gamma"][:, 1:].max().item() > 0.02, "Analytical burst/epistemic gamma must activate!"
        for k in [1, 2, 4, 5, 12, 19]:
            r_mut, t_mut = r.clone(), t.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut = model(q, c, r_mut, t_mut, valid)
            assert (base["probs"][:, :k] - mut["probs"][:, :k]).abs().max().item() == 0.0
            assert (base["gamma"][:, :k] - mut["gamma"][:, :k]).abs().max().item() == 0.0
            for tk in ["tower1", "tower2", "tower3", "tower4"]:
                assert (base[tk]["logits"][:, :k] - mut[tk]["logits"][:, :k]).abs().max().item() == 0.0

    # 2) Exact 0.0 pre-response causality even in train() mode with burst_hist_r_drop!
    model.train()
    torch.manual_seed(12345)
    tr_base = model(q, c, r, t, valid)
    for k in [2, 5, 12]:
        r_mut, t_mut = r.clone(), t.clone()
        r_mut[:, k:] = 1 - r_mut[:, k:]
        t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
        torch.manual_seed(12345)
        tr_mut = model(q, c, r_mut, t_mut, valid)
        assert (tr_base["probs"][:, :k] - tr_mut["probs"][:, :k]).abs().max().item() == 0.0

    # 3) Frozen fusion calibration: fusion_scale == 1.0, fusion_bias == 0.0, requires_grad == False
    assert not model.fusion.fusion_scale.requires_grad
    assert not model.fusion.fusion_bias.requires_grad
    assert model.fusion.fusion_scale.item() == 1.0
    assert model.fusion.fusion_bias.item() == 0.0

    # 4) Exact 0.0 cross-tower gradient isolation under LOTO + All-Tower Fair Loss + OOF-KD!
    teacher_z = torch.randn_like(tr_base["logits"])
    kd_mask = smask.clone()
    model.zero_grad()
    outs = model(q, c, r, t, valid)
    # Check that LOTO loss term for tower1 NEVER backprops into tower2/3/4
    l_dict = compute_any_equikt_loss(outs, r[:, 1:], smask, cfg, epoch=10, teacher_z=teacher_z, kd_mask=kd_mask)
    assert torch.isfinite(l_dict["total"])
    assert l_dict["loss_loto"].item() > 0.0
    l_dict["total"].backward()
    for tk in ["tower1", "tower2", "tower3", "tower4"]:
        has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in getattr(model, tk).parameters())
        assert has_grad, f"{tk} received zero gradient!"
    assert model.fusion.fusion_scale.grad is None
    assert model.fusion.fusion_bias.grad is None

    # Explicit cross-tower LOTO isolation check: mutate tower2 logit directly and verify tower1's LOTO grad
    # has zero path into tower2 parameters!
    model.zero_grad()
    outs_iso = model(q, c, r, t, valid)
    from pykt.models.equikt_v4 import _bernoulli_forward_kl
    mu_other = torch.stack(
        [outs_iso["tower2"]["logits"].detach(), outs_iso["tower3"]["logits"].detach(), outs_iso["tower4"]["logits"].detach()],
        dim=-1,
    ).mean(dim=-1)
    loto_t1 = _bernoulli_forward_kl(outs_iso["tower1"]["logits"], mu_other, smask.float())
    loto_t1.backward()
    for tk in ["tower2", "tower3", "tower4"]:
        for nm, p in getattr(model, tk).named_parameters():
            assert p.grad is None, f"LOTO leaked gradient into {tk}.{nm}!"

    # 5) Bit-exact checkpoint save/reload
    model.eval()
    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]
    fp = tmp_path / f"v5_quad_ts{int(has_timestamps)}.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, fp)
    reloaded, _, _ = load_equikt_checkpoint(str(fp), map_location="cpu")
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]
    assert (p_before - p_after).abs().max().item() == 0.0




def test_oof_kd_slice_alignment():
    """Verify exact 1-to-1 alignment between teacher_z and target positions in _slice_pad_record."""
    from scripts.equikt.data import _slice_pad_record

    L = 30
    rec = {
        "uid": 7,
        "oof_idx": 1,
        "q": np.arange(L, dtype=np.int64),
        "c": np.zeros((L, 4), dtype=np.int64),
        "r": np.arange(L, dtype=np.int64) % 2,
        "t": np.arange(L, dtype=np.int64) * 1000,
        "length": L,
        # teacher_z[i] corresponds to target qidx = i + 1
        "teacher_z": np.arange(1, L, dtype=np.float32) * 0.1,
    }
    item = _slice_pad_record(rec, start=5, stop=15, max_len=20, max_concepts=4, score_from=1)
    # Targets in slice [5:15] are absolute qidx = 6..14 -> teacher_z should be [0.6, 0.7, ..., 1.4]
    expected = np.arange(6, 15, dtype=np.float32) * 0.1
    assert np.allclose(item["teacher_z"][:9].numpy(), expected, atol=1e-6)
    assert item["kd_mask"][:9].all().item()
    assert not item["kd_mask"][9:].any().item()


@pytest.mark.parametrize("has_timestamps", [True, False])
def test_equikt_v5_penta_psych_ctx_tcn_and_log_step_causality(has_timestamps, tmp_path):
    """Verify exact 0.0 pre-response causality, 0.0 5-tower gradient isolation, and bit-exact reload
    for EquiKT v5-Penta (GRU + Explicit PsychV5 + AKT PowerLaw + Mamba + Causal Dilated TCN)."""
    torch.manual_seed(2026)
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        emb_size=16,
        hidden_size=24,
        svd_dim=8,
        num_attn_heads=2,
        tower1_emb=24,
        akt_emb=24,
        akt_heads=2,
        akt_layers=1,
        akt_use_log_step=True,
        mamba_emb=24,
        mamba_layers=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        tcn_emb=24,
        dropout=0.0,
        tower1_dropout=0.0,
        akt_dropout=0.0,
        mamba_dropout=0.0,
        tcn_dropout=0.0,
        hist_r_drop=0.0,
        tower1_hist_r_drop=0.0,
        akt_hist_r_drop=0.0,
        mamba_hist_r_drop=0.0,
        tcn_hist_r_drop=0.0,
        use_v5_psych_ctx=True,
        arch_mode="equikt_v5_penta",
        use_fixed_fusion=True,
        freeze_fusion_cal=True,
        fusion_tower_weights="0.27,0.34,0.18,0.10,0.11",
        use_vol_shrink=True,
        vol_shrink_fixed=0.02,
        vol_shrink_burst=0.10,
        vol_shrink_epist=0.06,
        all_tower_seq_bce=0.15,
        all_tower_rank=0.08,
        loto_weight=0.08,
        loto_warmup_epochs=1,
        has_timestamps=has_timestamps,
    )
    model = build_equikt_model(cfg).eval()
    _attach_priors(model, 30, 12, 8)
    q, c, r, t, valid, smask = _make_batch()
    if has_timestamps:
        t[:, 4] = t[:, 3]
        t[:, 5] = t[:, 4]
        t[:, 6] = t[:, 5]

    with torch.no_grad():
        base = model(q, c, r, t, valid)
        for k in [1, 2, 4, 6, 12, 19]:
            r_mut, t_mut = r.clone(), t.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut = model(q, c, r_mut, t_mut, valid)
            assert (base["probs"][:, :k] - mut["probs"][:, :k]).abs().max().item() == 0.0
            for tk in ["tower1", "tower2", "tower3", "tower4", "tower5"]:
                assert (base[tk]["logits"][:, :k] - mut[tk]["logits"][:, :k]).abs().max().item() == 0.0

    # Exact 5-tower gradient isolation + finite loss + R-Drop
    model.train()
    from pykt.models.equikt_v4 import compute_isolated_rdrop_loss

    model.zero_grad()
    outs_a = model(q, c, r, t, valid)
    outs_b = model(q, c, r, t, valid)
    loss = (
        0.5 * (compute_any_equikt_loss(outs_a, r[:, 1:], smask, cfg, epoch=5)["total"]
               + compute_any_equikt_loss(outs_b, r[:, 1:], smask, cfg, epoch=5)["total"])
        + 0.25 * compute_isolated_rdrop_loss(outs_a, outs_b, smask)
    )
    assert torch.isfinite(loss)
    loss.backward()
    for tk in ["tower1", "tower2", "tower3", "tower4", "tower5"]:
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in getattr(model, tk).parameters())

    # Bit-exact checkpoint save/reload
    model.eval()
    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]
    fp = tmp_path / f"v5_penta_ts{int(has_timestamps)}.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, fp)
    reloaded, _, _ = load_equikt_checkpoint(str(fp), map_location="cpu")
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]
    assert (p_before - p_after).abs().max().item() == 0.0



def test_v6_causal_ema_and_slot_recurrence_exact_equivalence():
    """Verify parallel Toeplitz/log-decay implementations match sequential recurrences exactly (zero overflow!)."""
    from pykt.models.equikt import _causal_ema_exclusive, _causal_ema_inclusive
    from pykt.models.equikt_v4 import ImplicitSlotMemoryTower

    torch.manual_seed(123)
    x = torch.randn(3, 40, 8)
    # 1) Exclusive EMA
    par_exc = _causal_ema_exclusive(x, 0.90)
    state = torch.zeros(3, 8)
    seq_exc = []
    for i in range(40):
        seq_exc.append(state.clone())
        state = 0.90 * state + x[:, i]
    seq_exc = torch.stack(seq_exc, dim=1)
    assert (par_exc - seq_exc).abs().max().item() < 1e-5

    # 2) Inclusive EMA
    par_inc = _causal_ema_inclusive(x, 0.94)
    state = torch.zeros(3, 8)
    wsum = 0.0
    seq_inc = []
    for i in range(40):
        state = 0.94 * state + x[:, i]
        wsum = 0.94 * wsum + 1.0
        seq_inc.append(state / wsum)
    seq_inc = torch.stack(seq_inc, dim=1)
    assert (par_inc - seq_inc).abs().max().item() < 1e-5

    # 3) Slot memory parallel vs sequential recurrence
    cfg = EquiKTConfig(num_q=30, num_c=10, slot_emb=32, slot_num_slots=8, has_timestamps=True)
    slot_tower = ImplicitSlotMemoryTower(cfg).eval()
    B, T, M, dv = 3, 45, 8, slot_tower.slot_dim
    w_past = torch.softmax(torch.randn(B, T, M), dim=-1)
    w_next = torch.softmax(torch.randn(B, T, M), dim=-1)
    alpha = torch.empty(B, T, M).uniform_(0.55, 0.99)
    add_v = torch.randn(B, T, dv).tanh()
    v_past_f = torch.ones(B, T, 1)
    v_past_f[1, 30:] = 0.0
    r_par, m_par = slot_tower._run_slot_recurrence(w_past, w_next, alpha, add_v, v_past_f, force_recurrent=False)
    r_seq, m_seq = slot_tower._run_slot_recurrence(w_past, w_next, alpha, add_v, v_past_f, force_recurrent=True)
    assert (r_par - r_seq).abs().max().item() < 1e-5
    assert (m_par - m_seq).abs().max().item() < 1e-5


@pytest.mark.parametrize("arch_mode", ["equikt_v6_quad_slot", "equikt_v6_penta_slot"])
@pytest.mark.parametrize("has_timestamps", [True, False])
def test_v6_strict_causality_isolation_and_reload(arch_mode: str, has_timestamps: bool, tmp_path):
    """Exact 0.0 pre-response causality (r[>=k] & t[>=k]), exact 0.0 fusion->tower gradient isolation, and reload."""
    torch.manual_seed(2026)
    is_penta = arch_mode == "equikt_v6_penta_slot"
    tw = "0.25,0.32,0.20,0.10,0.13" if is_penta else "0.28,0.35,0.22,0.15"
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        svd_dim=8,
        tower1_emb=48,
        akt_emb=32,
        akt_heads=4,
        akt_layers=1,
        mamba_emb=32,
        mamba_layers=1,
        slot_emb=32,
        slot_num_slots=8,
        arch_mode=arch_mode,
        has_timestamps=has_timestamps,
        use_v5_psych_ctx=True,
        use_v6_fisher_ctx=True,
        akt_use_log_step=True,
        akt_v6_upgrade=True,
        t1_v6_upgrade=True,
        use_fixed_fusion=True,
        freeze_fusion_cal=True,
        fusion_tower_weights=tw,
        use_vol_shrink=True,
        vol_shrink_fixed=0.04,
        all_tower_seq_bce=0.12,
        all_tower_rank=0.06,
        dropout=0.1,
    )
    model = build_equikt_model(cfg)
    _attach_priors(model, 30, 12, 8)
    model.eval()
    q, c, r, t, valid, smask = _make_batch()
    if has_timestamps:
        # Inject dt==0 bursts AND >=30min session breaks to stress burst_acc_gap & post_break_acc_gap
        t[:, 4] = t[:, 3]
        t[:, 5] = t[:, 4]
        t[:, 10] = t[:, 9] + 3_600_000
        t[:, 15] = t[:, 14]

    tower_keys = ["tower1", "tower2", "tower3", "tower4"] + (["tower5"] if is_penta else [])
    with torch.no_grad():
        base = model(q, c, r, t, valid)
        for k in [1, 2, 4, 5, 10, 15, 20]:
            r_mut, t_mut = r.clone(), t.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            t_mut[:, k:] = t_mut[:, k:] + 9_999_999_999
            mut = model(q, c, r_mut, t_mut, valid)
            assert (base["probs"][:, :k] - mut["probs"][:, :k]).abs().max().item() == 0.0
            for tk in tower_keys:
                assert (base[tk]["logits"][:, :k] - mut[tk]["logits"][:, :k]).abs().max().item() == 0.0

    # Strict 0.0 stop-grad isolation from fusion output back into EVERY tower
    model.train()
    model.zero_grad()
    outs_iso = model(q, c, r, t, valid)
    assert not outs_iso["logits"].requires_grad  # fixed fusion + frozen cal + stop-grad => zero autograd path to towers!

    # Finite full loss + isolated R-Drop + non-zero tower grads
    from pykt.models.equikt_v4 import compute_isolated_rdrop_loss

    model.zero_grad()
    outs_a = model(q, c, r, t, valid)
    outs_b = model(q, c, r, t, valid)
    loss = (
        0.5 * (compute_any_equikt_loss(outs_a, r[:, 1:], smask, cfg, epoch=5)["total"]
               + compute_any_equikt_loss(outs_b, r[:, 1:], smask, cfg, epoch=5)["total"])
        + 0.25 * compute_isolated_rdrop_loss(outs_a, outs_b, smask)
    )
    assert torch.isfinite(loss)
    loss.backward()
    for tk in tower_keys:
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in getattr(model, tk).parameters())

    # Exact 0.0 checkpoint save & reload
    model.eval()
    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]
    fp = tmp_path / f"{arch_mode}_ts{int(has_timestamps)}.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, fp)
    reloaded, _, _ = load_equikt_checkpoint(str(fp), map_location="cpu")
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]
    assert (p_before - p_after).abs().max().item() == 0.0


def test_v6_dev_simplex_and_async_reload(tmp_path):
    """Verify convex DEV simplex fitter, per-tower async state assembly, and exact 0.0 checkpoint reload."""
    import sys

    sys.path.insert(0, "/root/pykt-toolkit/scripts/equikt")
    from train import average_state_dicts, fit_dev_simplex_weights

    rng = np.random.default_rng(7)
    N = 4000
    z_true = rng.normal(0.0, 1.4, size=N)
    y = (rng.random(N) < 1.0 / (1.0 + np.exp(-z_true))).astype(np.float64)
    # Tower 2 is sharp, Tower 3 is good, Tower 1 is noisy
    z1 = z_true + rng.normal(0.0, 1.2, size=N)
    z2 = z_true + rng.normal(0.0, 0.25, size=N)
    z3 = z_true + rng.normal(0.0, 0.55, size=N)
    tp = {
        "tower1": 1.0 / (1.0 + np.exp(-z1)),
        "tower2": 1.0 / (1.0 + np.exp(-z2)),
        "tower3": 1.0 / (1.0 + np.exp(-z3)),
    }
    bad_prior = np.array([0.60, 0.20, 0.20])
    keys, w_opt = fit_dev_simplex_weights(tp, y, prior_w=bad_prior, min_w=0.05, l2_reg=0.002)
    assert keys == ["tower1", "tower2", "tower3"]
    assert abs(float(w_opt.sum()) - 1.0) < 1e-6
    assert np.all(w_opt >= 0.05 - 1e-6)
    assert w_opt[1] > w_opt[2] > w_opt[0], f"Expected w2 > w3 > w1, got {w_opt}"

    # Verify updating prior_weights + cfg.fusion_tower_weights reloads bit-for-bit via load_equikt_checkpoint
    cfg = EquiKTConfig(
        num_q=30,
        num_c=12,
        max_concepts=3,
        emb_size=32,
        hidden_size=48,
        svd_dim=8,
        tower1_emb=48,
        akt_emb=32,
        akt_heads=4,
        akt_layers=1,
        arch_mode="equikt_v4",
        tri_t3_mode="akt",
        has_timestamps=True,
        use_fixed_fusion=True,
        freeze_fusion_cal=True,
        fusion_tower_weights="0.60,0.20,0.20",
        use_vol_shrink=True,
        vol_shrink_fixed=0.04,
        dropout=0.1,
    )
    model = build_equikt_model(cfg)
    _attach_priors(model, 30, 12, 8)
    model.eval()
    # Simulate async per-tower state dict assembly
    sd_a = {k: v.clone() for k, v in model.state_dict().items()}
    sd_b = {k: (v + 0.01 if v.is_floating_point() else v.clone()) for k, v in sd_a.items()}
    async_sd = dict(sd_a)
    async_sd.update({k: v for k, v in average_state_dicts([sd_a, sd_b]).items() if k.startswith("tower2.")})
    model.load_state_dict(async_sd)

    opt_w_str = ",".join(f"{float(v):.9g}" for v in w_opt)
    opt_w_t = torch.tensor([float(x) for x in opt_w_str.split(",")], dtype=torch.float32)
    opt_w_t = opt_w_t / opt_w_t.sum().clamp_min(1e-6)
    with torch.no_grad():
        model.fusion.prior_weights.copy_(opt_w_t.to(dtype=model.fusion.prior_weights.dtype))
    cfg.fusion_tower_weights = opt_w_str

    q, c, r, t, valid, _ = _make_batch()
    with torch.no_grad():
        p_before = model(q, c, r, t, valid)["probs"]
    fp = tmp_path / "async_simplex.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": async_sd}, fp)
    reloaded, cfg_r, _ = load_equikt_checkpoint(str(fp), map_location="cpu")
    with torch.no_grad():
        p_after = reloaded(q, c, r, t, valid)["probs"]
    assert (p_before - p_after).abs().max().item() == 0.0
    assert np.allclose(reloaded.fusion.prior_weights.numpy(), w_opt, atol=1e-5)


