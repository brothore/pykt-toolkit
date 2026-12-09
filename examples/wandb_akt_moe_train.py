"""Standard pyKT CLI training entry point for standalone registered model ``akt_moe``."""
import argparse

try:
    from .wandb_train import main
except ImportError:
    from wandb_train import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="nips_task34")
    parser.add_argument("--model_name", type=str, default="akt_moe")
    parser.add_argument("--emb_type", type=str, default="qid")
    parser.add_argument("--save_dir", type=str, default="saved_model")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--d_ff", type=int, default=64)
    parser.add_argument("--num_attn_heads", type=int, default=4)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--random_rev", type=float, default=0.0)

    # MoE parameters (defaults set to frozen champion AKTMoE-V3 3-Peer Orthogonal Multi-Pathway MoE)
    parser.add_argument("--moe_placement", type=str, default="retriever", choices=["none", "retriever", "all"])
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--use_shared_expert", type=int, default=1)
    parser.add_argument("--expert_d_ff", type=int, default=32)
    parser.add_argument("--routed_init_scale", type=float, default=0.1)
    parser.add_argument("--router_mode", type=str, default="hierarchical", choices=["token", "state", "hierarchical"])
    parser.add_argument("--router_temp", type=float, default=1.0)
    parser.add_argument("--router_noise_std", type=float, default=0.0)
    parser.add_argument("--traj_ema_alpha", type=float, default=0.12)
    parser.add_argument("--balance_loss_weight", type=float, default=0.01)
    parser.add_argument("--z_loss_weight", type=float, default=1e-4)
    parser.add_argument("--use_decay_moe", type=int, default=0)
    parser.add_argument("--num_decay_experts", type=int, default=4)
    parser.add_argument("--head_moe_mode", type=str, default="standard", choices=["standard", "heterogeneous", "heterogeneous_v2", "mlp_moe"])
    parser.add_argument("--head_num_mlp_experts", type=int, default=2)
    parser.add_argument("--head_aux_weight", type=float, default=1.0)
    parser.add_argument("--head_detach_experts", type=int, default=0)
    parser.add_argument("--head_router_traj_only", type=int, default=0)
    parser.add_argument("--hist_r_drop", type=float, default=0.0)
    parser.add_argument("--moe_arch", type=str, default="v2_multipath", choices=["v1", "v2_multipath"])
    parser.add_argument("--use_q_lowrank", type=int, default=1)
    parser.add_argument("--q_rank", type=int, default=16)
    parser.add_argument("--v2_experts", type=str, default="e1_e2_e3", choices=["e1_e2_e3_e4", "e1_e2_e3", "e1_e2"])
    parser.add_argument("--v2_e2_mode", type=str, default="enhanced", choices=["basic", "enhanced"])
    parser.add_argument("--v2_e3_mode", type=str, default="powerlaw", choices=["basic", "powerlaw"])
    parser.add_argument("--v2_e1_std_readout", type=int, default=1)
    parser.add_argument("--v2_rec_dim", type=int, default=96)
    parser.add_argument("--v2_mem_dim", type=int, default=64)
    parser.add_argument("--v2_fast_dropout", type=float, default=0.40)
    parser.add_argument("--v2_q_reg", type=float, default=3e-4)
    parser.add_argument("--v2_gate_mode", type=str, default="traj_trust", choices=["full", "traj_trust"])
    parser.add_argument("--v2_weight_floor", type=float, default=0.05)
    parser.add_argument("--v2_gate_noise", type=float, default=0.0)
    parser.add_argument("--v2_compact_e3", type=int, default=0)
    parser.add_argument("--v2_gate_detach", type=int, default=1)

    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--use_trained", type=int, default=0)
    parser.add_argument("--add_uuid", type=int, default=1)

    args = parser.parse_args()
    params = vars(args)
    for bkey in (
        "use_shared_expert",
        "use_decay_moe",
        "head_detach_experts",
        "head_router_traj_only",
        "use_q_lowrank",
        "v2_gate_detach",
        "v2_e1_std_readout",
        "v2_compact_e3",
    ):
        params[bkey] = bool(params[bkey])
    main(params)
