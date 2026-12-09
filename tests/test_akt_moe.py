"""Unit, causality, registration, and compatibility tests for standalone AKTMoE."""
from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import pytest
import torch

from pykt.config.config import hasearly
from pykt.models.akt_moe import (
    AKTMoE,
    CTX_DIM,
    causal_ema,
    compute_causal_trajectory_context,
)
from pykt.models.init_model import init_model
from pykt.models.train_model import model_forward


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_original_akt_unmodified():
    """Original pykt/models/akt.py must remain untouched."""
    diff = subprocess.check_output(
        ["git", "diff", "--", "pykt/models/akt.py"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    assert diff == "", f"pykt/models/akt.py should not be modified:\n{diff}"


def test_pykt_registration_and_early_fusion_compat():
    """Verify akt_moe registers cleanly in init_model, hasearly, train_model, and model.out."""
    assert "akt_moe" in hasearly
    data_config = {"num_c": 20, "num_q": 60, "emb_path": ""}
    model_config = {
        "d_model": 32,
        "n_blocks": 2,
        "num_attn_heads": 4,
        "dropout": 0.1,
        "d_ff": 32,
        "moe_placement": "retriever",
        "num_experts": 4,
        "router_mode": "hierarchical",
        "use_decay_moe": True,
        "head_moe_mode": "heterogeneous",
        "head_aux_weight": 0.1,
    }
    model = init_model("akt_moe", copy.deepcopy(model_config), data_config, emb_type="qid")
    assert isinstance(model, AKTMoE)
    assert model.model_name == "akt_moe"

    dev = next(model.parameters()).device
    B, L = 4, 16
    c = torch.randint(0, 20, (B, L), device=dev)
    q = torch.randint(0, 60, (B, L), device=dev)
    r = torch.randint(0, 2, (B, L), device=dev)

    model.eval()
    with torch.no_grad():
        preds, reg_loss, concat_q = model(c, r, q, qtest=True)
        assert preds.shape == (B, L)
        assert torch.isfinite(preds).all()
        assert (preds >= 0.0).all() and (preds <= 1.0).all()
        assert torch.isfinite(reg_loss)
        # pyKT evaluate_model.py early_fusion calls model.out(curhs[0]) directly
        early_logits = model.out(concat_q).squeeze(-1)
        early_preds = torch.sigmoid(early_logits)
        assert torch.allclose(preds, early_preds, atol=1e-6)

    # Verify pyKT train_model.model_forward works end-to-end
    model.train()
    batch = {
        "qseqs": q[:, :-1],
        "cseqs": c[:, :-1],
        "rseqs": r[:, :-1],
        "tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "shft_qseqs": q[:, 1:],
        "shft_cseqs": c[:, 1:],
        "shft_rseqs": r[:, 1:],
        "shft_tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "masks": torch.ones((B, L - 1), dtype=torch.bool, device=dev),
        "smasks": torch.ones((B, L - 1), dtype=torch.bool, device=dev),
    }
    loss = model_forward(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    # Verify per-sample loss path (return_per_sample=True)
    per_sample = model_forward(model, batch, return_per_sample=True)
    assert per_sample.shape == (B,)
    assert torch.isfinite(per_sample).all()


@pytest.mark.parametrize("alpha", [0.1, 0.25, 0.5, 1.0])
def test_causal_ema_exact_and_causal(alpha: float):
    torch.manual_seed(0)
    x = torch.randn(3, 25, 6)
    y = causal_ema(x, alpha)
    # Compare against explicit sequential recurrence
    ref = torch.zeros_like(x)
    ref[:, 0] = x[:, 0]
    for t in range(1, x.size(1)):
        ref[:, t] = alpha * x[:, t] + (1.0 - alpha) * ref[:, t - 1]
    assert torch.allclose(y, ref, atol=1e-6)

    # Adversarial future mutation check
    x_mut = x.clone()
    x_mut[:, 10:] = torch.randn_like(x_mut[:, 10:]) * 50.0
    y_mut = causal_ema(x_mut, alpha)
    assert (y[:, :10] - y_mut[:, :10]).abs().max().item() == 0.0


def test_causal_trajectory_context_zero_leakage():
    """Mutating target[:, k:] must produce bit-exact 0.0 change on context[:, :k+1]."""
    torch.manual_seed(7)
    B, L = 4, 30
    c = torch.randint(0, 12, (B, L))
    q = torch.randint(0, 40, (B, L))
    r = torch.randint(0, 2, (B, L))
    pdiff = torch.randn(B, L, 1)

    ctx_orig = compute_causal_trajectory_context(c, r, q, pdiff)
    assert ctx_orig.shape == (B, L, CTX_DIM)
    assert torch.isfinite(ctx_orig).all()

    for k in [0, 1, 2, 5, 14, 29]:
        r_mut = r.clone()
        r_mut[:, k:] = 1 - r_mut[:, k:]
        ctx_mut = compute_causal_trajectory_context(c, r_mut, q, pdiff)
        diff = (ctx_orig[:, : k + 1] - ctx_mut[:, : k + 1]).abs().max().item()
        assert diff == 0.0, f"Context leakage at cutoff k={k}: max diff={diff}"


@pytest.mark.parametrize(
    "variant_name,moe_cfg",
    [
        (
            "P1_retriever_ffn_token_soft",
            dict(moe_placement="retriever", num_experts=4, top_k=0, router_mode="token"),
        ),
        (
            "P1b_retriever_ffn_token_top2",
            dict(moe_placement="retriever", num_experts=4, top_k=2, router_mode="token"),
        ),
        (
            "P1c_all_ffn_token",
            dict(moe_placement="all", num_experts=4, top_k=0, router_mode="token"),
        ),
        (
            "P2_state_routed_ffn",
            dict(moe_placement="retriever", num_experts=4, top_k=0, router_mode="state"),
        ),
        (
            "P3_decay_plus_hetero_head",
            dict(
                moe_placement="none",
                router_mode="state",
                use_decay_moe=True,
                num_decay_experts=4,
                head_moe_mode="heterogeneous",
                head_num_mlp_experts=2,
            ),
        ),
        (
            "P4_full_hierarchical_moe",
            dict(
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                router_mode="hierarchical",
                traj_ema_alpha=0.25,
                use_decay_moe=True,
                num_decay_experts=4,
                head_moe_mode="heterogeneous",
                head_num_mlp_experts=2,
                head_aux_weight=0.1,
            ),
        ),
        (
            "P4b_mlp_head_moe_no_pid",
            dict(
                moe_placement="retriever",
                num_experts=4,
                top_k=2,
                router_mode="hierarchical",
                head_moe_mode="mlp_moe",
                head_num_mlp_experts=4,
            ),
        ),
        (
            "P4c_hetero_v2_traj_only",
            dict(
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                traj_ema_alpha=0.15,
                head_moe_mode="heterogeneous_v2",
                head_num_mlp_experts=2,
                head_aux_weight=0.25,
                head_router_traj_only=True,
            ),
        ),
        (
            "V2a_multipath_stopgrad",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                routed_init_scale=0.1,
                router_mode="hierarchical",
                traj_ema_alpha=0.15,
                use_q_lowrank=True,
                q_rank=16,
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
        (
            "V2b_multipath_joint",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                use_q_lowrank=True,
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_gate_detach=False,
                head_aux_weight=0.25,
            ),
        ),
        (
            "V2c_multipath_nopid",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
        (
            "V25_sync3_trajtrust",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                use_q_lowrank=True,
                v2_experts="e1_e2_e3",
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_compact_e3=True,
                v2_fast_dropout=0.45,
                v2_gate_mode="traj_trust",
                v2_weight_floor=0.15,
                v2_gate_noise=0.15,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
        (
            "V25_sync2_e1e2",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                use_q_lowrank=True,
                v2_experts="e1_e2",
                v2_rec_dim=48,
                v2_fast_dropout=0.45,
                v2_gate_mode="traj_trust",
                v2_weight_floor=0.20,
                v2_e1_std_readout=True,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
        (
            "V3_peer3_enhanced_powerlaw",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                use_q_lowrank=True,
                v2_experts="e1_e2_e3",
                v2_e2_mode="enhanced",
                v2_e3_mode="powerlaw",
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_fast_dropout=0.35,
                v2_gate_mode="traj_trust",
                v2_weight_floor=0.05,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
        (
            "V3_peer3_nopid",
            dict(
                moe_arch="v2_multipath",
                moe_placement="retriever",
                num_experts=4,
                top_k=0,
                expert_d_ff=32,
                router_mode="hierarchical",
                v2_experts="e1_e2_e3",
                v2_e2_mode="enhanced",
                v2_e3_mode="powerlaw",
                v2_rec_dim=48,
                v2_mem_dim=32,
                v2_gate_mode="traj_trust",
                v2_weight_floor=0.05,
                v2_gate_detach=True,
                head_aux_weight=1.0,
            ),
        ),
    ],
)
def test_strict_causality_all_moe_variants(variant_name: str, moe_cfg: dict):
    """Adversarial test: mutating target[:, k:] MUST produce exact 0.0 change on preds[:, :k+1].

    At step k, preds[:, k] predicts r_k from (c_{0..k}, q_{0..k}, r_{0..k-1}),
    so flipping r_k..r_{L-1} must have zero effect on preds[:, 0..k].
    """
    torch.manual_seed(42)
    n_pid = 0 if variant_name in ("P4b_mlp_head_moe_no_pid", "V2c_multipath_nopid", "V3_peer3_nopid") else 50
    model = AKTMoE(
        n_question=15,
        n_pid=n_pid,
        d_model=32,
        n_blocks=2,
        dropout=0.0,
        d_ff=32,
        num_attn_heads=4,
        **moe_cfg,
    )
    model.eval()

    B, L = 3, 24
    c = torch.randint(0, 15, (B, L))
    q = torch.randint(0, 50, (B, L)) if n_pid > 0 else None
    r = torch.randint(0, 2, (B, L))

    with torch.no_grad():
        preds_orig, _ = model(c, r, q)
        for k in [0, 1, 2, 7, 15, 23]:
            r_mut = r.clone()
            r_mut[:, k:] = 1 - r_mut[:, k:]
            preds_mut, _ = model(c, r_mut, q)
            max_diff = (preds_orig[:, : k + 1] - preds_mut[:, : k + 1]).abs().max().item()
            assert max_diff == 0.0, f"{variant_name} leaked target[:, {k}:] into preds[:, :{k+1}] (diff={max_diff})"


def test_gradient_flow_all_experts_and_routers():
    """Ensure every FFN expert, decay expert, head expert, and router receives finite non-zero gradients."""
    torch.manual_seed(123)
    model = AKTMoE(
        n_question=15,
        n_pid=50,
        d_model=32,
        n_blocks=2,
        dropout=0.1,
        d_ff=32,
        num_attn_heads=4,
        moe_placement="retriever",
        num_experts=4,
        top_k=0,
        router_mode="hierarchical",
        use_decay_moe=True,
        num_decay_experts=4,
        head_moe_mode="heterogeneous",
        head_num_mlp_experts=2,
        head_aux_weight=0.1,
    )
    model.train()
    B, L = 4, 20
    c = torch.randint(0, 15, (B, L))
    q = torch.randint(0, 50, (B, L))
    r = torch.randint(0, 2, (B, L))
    sm = torch.ones((B, L - 1), dtype=torch.bool)

    preds, reg_loss = model(c, r, q)
    bce = torch.nn.functional.binary_cross_entropy(preds[:, 1:], r[:, 1:].float())
    head_aux = model.compute_head_expert_aux_loss(r[:, 1:], sm)
    loss = bce + reg_loss + head_aux
    loss.backward()

    # Check diagnostics populated
    diag = model.get_moe_diagnostics()
    assert len(diag["ffn_weights"]) == 2
    assert len(diag["decay_weights"]) == 2
    assert diag["head_weights"].shape == (B, L, 4)

    # Check router and expert parameters received finite gradients
    missing_grad = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing_grad.append(name)
        else:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
    assert not missing_grad, f"Parameters with missing grad: {missing_grad}"


def test_checkpoint_save_reload_exact():
    """Saved state_dict reloads bit-identically on CPU."""
    torch.manual_seed(9)
    cfg = dict(
        n_question=15,
        n_pid=40,
        d_model=32,
        n_blocks=2,
        dropout=0.2,
        d_ff=32,
        num_attn_heads=4,
        moe_placement="retriever",
        num_experts=4,
        router_mode="hierarchical",
        use_decay_moe=True,
        head_moe_mode="heterogeneous",
    )
    m1 = AKTMoE(**cfg)
    m1.eval()
    m2 = AKTMoE(**cfg)
    m2.load_state_dict(m1.state_dict())
    m2.eval()

    c = torch.randint(0, 15, (2, 18))
    q = torch.randint(0, 40, (2, 18))
    r = torch.randint(0, 2, (2, 18))
    with torch.no_grad():
        p1, _ = m1(c, r, q)
        p2, _ = m2(c, r, q)
    assert torch.equal(p1, p2)


def test_fast_strict_evaluator_matches_causal_reference_windows():
    """Verify evaluate_strict_questions is numerically identical to CausalReferenceWindows."""
    import sys
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(REPO_ROOT / "scripts/akt_moe"))
    sys.path.insert(0, str(REPO_ROOT / "scripts/qikt_switch"))
    from eval_strict import evaluate_strict_questions
    from reference_question_windows import CausalReferenceWindows

    # Synthetic students with multi-KC questions AND length > window_len (window_len=12)
    raw_df = pd.DataFrame(
        [
            {
                "uid": 101,
                "questions": ",".join(map(str, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])),
                "concepts": "0,1_2,3,4,5_6,7,8,9,10,11,12_13,14,0,1,2",
                "responses": "1,0,1,1,0,1,0,0,1,1,0,1,0,1,1",
                "timestamps": ",".join(map(str, [i * 60000 for i in range(15)])),
            },
            {
                "uid": 202,
                "questions": "3,4,5,6,7",
                "concepts": "2,3_4,5,6_7,8",
                "responses": "0,1,0,1,0",
                "timestamps": "0,60000,120000,180000,240000",
            },
        ]
    )

    torch.manual_seed(11)
    model = AKTMoE(
        n_question=20,
        n_pid=30,
        d_model=16,
        n_blocks=2,
        dropout=0.0,
        d_ff=16,
        num_attn_heads=2,
        moe_placement="retriever",
        num_experts=4,
        router_mode="hierarchical",
        use_decay_moe=True,
        head_moe_mode="heterogeneous",
    )
    model.eval()

    fast_frame, moe_diag = evaluate_strict_questions(
        model, raw_df, device=torch.device("cpu"), window_len=12, batch_size=8
    )
    assert "ffn_expert_loads_per_layer" in moe_diag
    assert "head_expert_loads" in moe_diag
    assert "decay_expert_loads" in moe_diag

    # Compute ground-truth via CausalReferenceWindows
    ref_ds = CausalReferenceWindows(raw_df, length=12)
    ref_rows = []
    with torch.no_grad():
        for i in range(len(ref_ds)):
            data, _gaps, meta = ref_ds[i]
            c = torch.cat([data["cseqs"][:1], data["shft_cseqs"]], dim=0).unsqueeze(0).long()
            r = torch.cat([data["rseqs"][:1], data["shft_rseqs"]], dim=0).unsqueeze(0).long()
            q = torch.cat([data["qseqs"][:1], data["shft_qseqs"]], dim=0).unsqueeze(0).long()
            preds, _ = model(c, r, q)
            score = float(preds[0, meta["target_index"]].item())
            ref_rows.append((meta["orirow"], meta["qidx"], meta["label"], score))

    ref_df = (
        pd.DataFrame(ref_rows, columns=["orirow", "qidx", "late_trues", "score"])
        .groupby(["orirow", "qidx"], sort=True)
        .agg(late_trues=("late_trues", "first"), late_mean=("score", "mean"))
        .reset_index()
    )
    fast_sorted = fast_frame.sort_values(["orirow", "qidx"]).reset_index(drop=True)
    assert (fast_sorted["orirow"] == ref_df["orirow"]).all()
    assert (fast_sorted["qidx"] == ref_df["qidx"]).all()
    assert (fast_sorted["late_trues"] == ref_df["late_trues"]).all()
    max_diff = np.max(np.abs(fast_sorted["late_mean"].to_numpy() - ref_df["late_mean"].to_numpy()))
    assert max_diff < 1e-6, f"Fast strict evaluator diverged from CausalReferenceWindows: {max_diff}"


def test_v2_multipath_gradient_isolation_and_pykt_compat():
    """Verify V2 stop-grad gate isolates expert grads, flows full aux grads, and matches model.out."""
    torch.manual_seed(77)
    data_config = {"num_c": 18, "num_q": 50, "emb_path": ""}
    mc = dict(
        d_model=32,
        n_blocks=2,
        num_attn_heads=4,
        dropout=0.1,
        d_ff=32,
        moe_arch="v2_multipath",
        moe_placement="retriever",
        num_experts=4,
        top_k=0,
        expert_d_ff=16,
        routed_init_scale=0.1,
        router_mode="hierarchical",
        traj_ema_alpha=0.15,
        use_q_lowrank=True,
        q_rank=8,
        v2_rec_dim=32,
        v2_mem_dim=32,
        v2_gate_detach=True,
        head_aux_weight=1.0,
    )
    model = init_model("akt_moe", copy.deepcopy(mc), data_config, emb_type="qid")
    dev = next(model.parameters()).device
    B, L = 3, 20
    c = torch.randint(0, 18, (B, L), device=dev)
    q = torch.randint(0, 50, (B, L), device=dev)
    r = torch.randint(0, 2, (B, L), device=dev)
    sm = torch.ones((B, L - 1), dtype=torch.bool, device=dev)

    # 1. Early-fusion model.out(concat_q) parity
    model.eval()
    with torch.no_grad():
        preds, _, concat_q = model(c, r, q, qtest=True)
        early_preds = torch.sigmoid(model.out(concat_q).squeeze(-1))
        assert torch.allclose(preds, early_preds, atol=1e-6)

    # 2. Strict gradient isolation: L_mix alone MUST NOT leak gradients to E1/E2/E3/E4!
    model.train()
    model.zero_grad()
    preds, _ = model(c, r, q)
    mix_bce = torch.nn.functional.binary_cross_entropy(preds[:, 1:], r[:, 1:].float())
    mix_bce.backward()
    for pname, p in model.named_parameters():
        if pname.startswith(("e1_", "e2_", "e3_", "e4_", "q_embed", "qa_embed", "model.")):
            assert p.grad is None, f"Gradient leaked from gate L_mix into expert param {pname}!"
    assert model.out.out_scale.grad is not None

    # 3. Full training loss via pyKT model_forward gives finite non-zero grads to EVERY parameter!
    model.zero_grad()
    batch = {
        "qseqs": q[:, :-1],
        "cseqs": c[:, :-1],
        "rseqs": r[:, :-1],
        "tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "shft_qseqs": q[:, 1:],
        "shft_cseqs": c[:, 1:],
        "shft_rseqs": r[:, 1:],
        "shft_tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "masks": torch.ones((B, L - 1), dtype=torch.bool, device=dev),
        "smasks": sm,
    }
    loss = model_forward(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"V2 params missing gradients: {missing}"
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in V2 param {n}"


def test_v25_sync3_param_groups_trust_region_and_isolation():
    """Verify V2.5 3-expert trust-region gate floor, param groups, and full grad flow."""
    torch.manual_seed(88)
    data_config = {"num_c": 18, "num_q": 50, "emb_path": ""}
    mc = dict(
        d_model=32,
        n_blocks=2,
        num_attn_heads=4,
        dropout=0.1,
        d_ff=32,
        moe_arch="v2_multipath",
        moe_placement="retriever",
        num_experts=4,
        top_k=0,
        expert_d_ff=16,
        routed_init_scale=0.1,
        router_mode="hierarchical",
        traj_ema_alpha=0.10,
        use_q_lowrank=True,
        q_rank=8,
        v2_experts="e1_e2_e3",
        v2_rec_dim=32,
        v2_mem_dim=32,
        v2_compact_e3=True,
        v2_fast_dropout=0.45,
        v2_q_reg=5e-4,
        v2_gate_mode="traj_trust",
        v2_weight_floor=0.15,
        v2_gate_noise=0.15,
        v2_gate_detach=True,
        head_aux_weight=1.0,
    )
    model = init_model("akt_moe", copy.deepcopy(mc), data_config, emb_type="qid")
    assert model.e4_irt is None
    assert model.out.num_experts == 3

    # Verify optimizer parameter groups cover 100% of trainable params with no overlap
    groups = model.get_optimizer_param_groups(lr=1e-3, v2_fast_lr_mult=0.35, v2_gate_lr_mult=0.5)
    assert len(groups) == 3
    all_grouped = [id(p) for g in groups for p in g["params"]]
    all_model = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(all_model)
    assert set(all_grouped) == set(all_model)
    assert abs(groups[0]["lr"] - 1e-3) < 1e-12
    assert abs(groups[1]["lr"] - 3.5e-4) < 1e-12
    assert abs(groups[2]["lr"] - 5e-4) < 1e-12

    dev = next(model.parameters()).device
    B, L = 3, 20
    c = torch.randint(0, 18, (B, L), device=dev)
    q = torch.randint(0, 50, (B, L), device=dev)
    r = torch.randint(0, 2, (B, L), device=dev)
    sm = torch.ones((B, L - 1), dtype=torch.bool, device=dev)

    model.eval()
    with torch.no_grad():
        preds, _, concat_q = model(c, r, q, qtest=True)
        early_preds = torch.sigmoid(model.out(concat_q).squeeze(-1))
        assert torch.allclose(preds, early_preds, atol=1e-6)
        w = model.out.last_weights
        assert w.shape == (B, L, 3)
        assert w.min().item() >= 0.15 - 1e-6
        assert torch.allclose(w.sum(dim=-1), torch.ones((B, L), device=dev), atol=1e-5)

    model.train()
    model.zero_grad()
    batch = {
        "qseqs": q[:, :-1],
        "cseqs": c[:, :-1],
        "rseqs": r[:, :-1],
        "tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "shft_qseqs": q[:, 1:],
        "shft_cseqs": c[:, 1:],
        "shft_rseqs": r[:, 1:],
        "shft_tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
        "masks": torch.ones((B, L - 1), dtype=torch.bool, device=dev),
        "smasks": sm,
    }
    loss = model_forward(model, batch)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"V2.5 params missing gradients: {missing}"


def test_v3_peer3_full_grad_flow_and_isolation():
    """Verify V3 (E1 AKT-MoE + E2 EnhancedDualGRU + E3 PowerLawKCBoost) grad flow & isolation."""
    torch.manual_seed(99)
    for n_pid in (50, 0):
        data_config = {"num_c": 18, "num_q": n_pid, "emb_path": ""}
        mc = dict(
            d_model=32,
            n_blocks=2,
            num_attn_heads=4,
            dropout=0.1,
            d_ff=32,
            moe_arch="v2_multipath",
            moe_placement="retriever",
            num_experts=4,
            top_k=0,
            expert_d_ff=16,
            routed_init_scale=0.1,
            router_mode="hierarchical",
            traj_ema_alpha=0.12,
            use_q_lowrank=(n_pid > 0),
            q_rank=8,
            v2_experts="e1_e2_e3",
            v2_e2_mode="enhanced",
            v2_e3_mode="powerlaw",
            v2_rec_dim=32,
            v2_mem_dim=32,
            v2_fast_dropout=0.35,
            v2_q_reg=3e-4,
            v2_gate_mode="traj_trust",
            v2_weight_floor=0.05,
            v2_gate_detach=True,
            head_aux_weight=1.0,
        )
        model = init_model("akt_moe", copy.deepcopy(mc), data_config, emb_type="qid")
        dev = next(model.parameters()).device
        B, L = 3, 20
        c = torch.randint(0, 18, (B, L), device=dev)
        q = torch.randint(0, max(1, n_pid), (B, L), device=dev) if n_pid > 0 else torch.zeros((B, L), dtype=torch.long, device=dev)
        r = torch.randint(0, 2, (B, L), device=dev)
        sm = torch.ones((B, L - 1), dtype=torch.bool, device=dev)

        # Gate isolation check
        model.train()
        model.zero_grad()
        preds, _ = model(c, r, q if n_pid > 0 else None)
        torch.nn.functional.binary_cross_entropy(preds[:, 1:], r[:, 1:].float()).backward()
        for pname, p in model.named_parameters():
            if pname.startswith(("e1_", "e2_", "e3_", "q_embed", "qa_embed", "model.")):
                assert p.grad is None, f"V3 grad leaked into {pname} (n_pid={n_pid})"

        # Full loss check: ZERO dead parameters!
        model.zero_grad()
        batch = {
            "qseqs": q[:, :-1],
            "cseqs": c[:, :-1],
            "rseqs": r[:, :-1],
            "tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
            "shft_qseqs": q[:, 1:],
            "shft_cseqs": c[:, 1:],
            "shft_rseqs": r[:, 1:],
            "shft_tseqs": torch.zeros((B, L - 1), dtype=torch.long, device=dev),
            "masks": torch.ones((B, L - 1), dtype=torch.bool, device=dev),
            "smasks": sm,
        }
        loss = model_forward(model, batch)
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"V3 params missing gradients (n_pid={n_pid}): {missing}"




