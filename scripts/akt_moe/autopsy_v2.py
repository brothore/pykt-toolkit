"""Forensic expert-by-expert autopsy for AKTMoE-V2 checkpoints.

Evaluates on dev (prefix-200 fast mode or exact full strict mode):
  1. Standalone performance of each individual expert (E1, E2, E3, E4):
     Pooled AUC, Macro AUC, Std, Range, TrimR, q95-05, Bot10, Top25, BCE, z_std.
  2. Pairwise 4x4 correlation matrix of per-student AUCs AND per-event logits.
  3. Leave-One-Expert-Out (LOO) ablations (renormalized gate weights without E_m).
  4. Equal-weight (1/4) average vs Learned Gate vs Oracle per-student best expert
     vs Zero-Flicker (student-mean gate) comparison.
  5. Within-student routing flicker (mean |w_t - w_{t-1}|) & per-regime weights.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/root/pykt-toolkit")
sys.path.insert(0, "/root/pykt-toolkit/scripts/akt_moe")

from pykt.models.init_model import init_model
from eval_strict import parse_raw_quelevel_for_akt


def load_fold_students(data_dir: str, fold: int = 0):
    df = pd.read_csv(os.path.join(data_dir, "train_valid_quelevel.csv"))
    sub = df[df["fold"] == fold].reset_index(drop=True)
    rows, _, _ = parse_raw_quelevel_for_akt(sub, window_len=200)
    return rows


def extract_v2_expert_logits_prefix200(
    model, students, device: torch.device, batch_size: int = 128
):
    """Fast prefix-200 forward capturing individual expert logits z_1..z_4 and gate weights w_1..w_4."""
    model.eval()
    max_len = 200
    n_stu = len(students)
    per_stu = []

    with torch.no_grad():
        for start in range(0, n_stu, batch_size):
            batch = students[start : start + batch_size]
            B = len(batch)
            L = max_len
            c_t = torch.zeros((B, L), dtype=torch.long, device=device)
            q_t = torch.zeros((B, L), dtype=torch.long, device=device)
            r_t = torch.zeros((B, L), dtype=torch.long, device=device)
            valid_q = []
            for i, s in enumerate(batch):
                exp = s["expanded"]
                sz = min(len(exp), L)
                q_t[i, :sz] = torch.from_numpy(exp[:sz, 0]).to(device)
                c_t[i, :sz] = torch.from_numpy(exp[:sz, 1]).to(device)
                r_t[i, :sz] = torch.from_numpy(exp[:sz, 2]).to(device)
                pos_list = []
                y_list = []
                for qidx in range(1, len(s["q"])):
                    st = s["starts"][qidx]
                    if st < L:
                        pos_list.append(st)
                        y_list.append(int(s["r"][qidx]))
                valid_q.append((pos_list, y_list))

            preds, _, concat_q = model(c_t, r_t, pid_data=q_t, qtest=True)
            M = model.out.num_experts
            z_all = concat_q[..., :M].cpu().numpy()  # (B, L, M)
            w_all = model.out.last_weights.cpu().numpy()  # (B, L, M)
            p_all = preds.cpu().numpy()  # (B, L)
            out_scale = float(model.out.out_scale.detach().cpu().item())
            out_bias = float(model.out.out_bias.detach().cpu().item())

            for i, s in enumerate(batch):
                pos_list, y_list = valid_q[i]
                if not pos_list:
                    continue
                pos = np.asarray(pos_list, dtype=np.int64)
                per_stu.append(
                    {
                        "uid": s["uid"],
                        "y": np.asarray(y_list, dtype=np.float64),
                        "p_mix": p_all[i, pos].astype(np.float64),
                        "z": z_all[i, pos, :].astype(np.float64),
                        "w": w_all[i, pos, :].astype(np.float64),
                        "out_scale": out_scale,
                        "out_bias": out_bias,
                    }
                )
    return per_stu


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def eval_variant(per_stu: List[Dict], fn, base_stu_aucs: Dict = None):
    stu_preds = {}
    stu_trues = {}
    all_p = []
    all_y = []
    for item in per_stu:
        p = fn(item)
        stu_preds[item["uid"]] = p
        stu_trues[item["uid"]] = item["y"]
        all_p.append(p)
        all_y.append(item["y"])

    all_p = np.concatenate(all_p)
    all_y = np.concatenate(all_y)
    pooled = float(roc_auc_score(all_y, all_p))
    eps = 1e-7
    p_clip = np.clip(all_p, eps, 1.0 - eps)
    bce = float(-(all_y * np.log(p_clip) + (1.0 - all_y) * np.log(1.0 - p_clip)).mean())

    # Primary cohort: n >= 20 and minority >= 5
    aucs = {}
    for uid in stu_trues:
        y = stu_trues[uid]
        p = stu_preds[uid]
        n = len(y)
        n_pos = int(y.sum())
        n_neg = n - n_pos
        if n >= 20 and min(n_pos, n_neg) >= 5:
            aucs[uid] = float(roc_auc_score(y, p))

    vals = np.array(list(aucs.values()), dtype=np.float64)
    vals_sorted = np.sort(vals)
    macro = float(vals.mean())
    std = float(vals.std(ddof=0))
    rng = float(vals_sorted[-1] - vals_sorted[0])
    trim_r = float(vals_sorted[-3] - vals_sorted[2])
    q95_05 = float(np.quantile(vals, 0.95) - np.quantile(vals, 0.05))
    k10 = max(1, int(round(0.10 * len(vals))))
    k25 = max(1, int(round(0.25 * len(vals))))
    bot10 = float(vals_sorted[:k10].mean())
    top25 = float(vals_sorted[-k25:].mean())

    res = {
        "n_primary": len(vals),
        "pooled": pooled,
        "macro": macro,
        "std": std,
        "range": rng,
        "trim_r": trim_r,
        "q95_05": q95_05,
        "bot10": bot10,
        "top25": top25,
        "bce": bce,
        "aucs": aucs,
    }
    if base_stu_aucs is not None:
        common = sorted(set(aucs.keys()) & set(base_stu_aucs.keys()))
        b_arr = np.array([base_stu_aucs[u] for u in common])
        m_arr = np.array([aucs[u] for u in common])
        order = np.argsort(b_arr)
        kb10 = max(1, int(round(0.10 * len(common))))
        kt25 = max(1, int(round(0.25 * len(common))))
        res["fixed_dBot10"] = float((m_arr[order[:kb10]] - b_arr[order[:kb10]]).mean())
        res["fixed_dTop25"] = float((m_arr[order[-kt25:]] - b_arr[order[-kt25:]]).mean())
    return res


def analyze_run(run_dir: str, students, data_cfg: Dict, device: torch.device, base_stu_aucs: Dict = None):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model_cfg = cfg["model_config"]
    model_name = cfg["model_name"]
    emb_type = cfg.get("emb_type", "qid")

    model = init_model(model_name, model_cfg, data_cfg, emb_type)
    ckpt_path = os.path.join(run_dir, "best_model.ckpt")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    t0 = time.time()
    per_stu = extract_v2_expert_logits_prefix200(model, students, device)
    dt = time.time() - t0
    M = per_stu[0]["z"].shape[-1]
    names = ["E1_AKT", "E2_GRU", "E3_KCMem", "E4_IRT"][:M]

    print(f"\n{'='*96}")
    print(f"V2 EXPERT FORENSIC AUTOPSY: {os.path.basename(run_dir)} (prefix-200, {len(per_stu)} students, {dt:.1f}s)")
    print(f"out_scale={per_stu[0]['out_scale']:.4f}, out_bias={per_stu[0]['out_bias']:.4f}")
    print(f"{'='*96}")

    # 1. Mixed, standalone, uniform, zero-flicker, LOO
    variants = []
    variants.append(("Learned_Gate_Mix", lambda it: it["p_mix"]))
    for m in range(M):
        variants.append((f"Solo_{names[m]}", lambda it, m=m: sigmoid(it["z"][:, m])))
    variants.append(("Uniform_Avg_Logit", lambda it: sigmoid(it["z"].mean(axis=-1))))
    variants.append((
        "ZeroFlicker_Gate",
        lambda it: sigmoid(it["out_scale"] * (it["w"].mean(axis=0, keepdims=True) * it["z"]).sum(axis=-1) + it["out_bias"]),
    ))
    for m in range(M):
        def _loo(it, drop_m=m):
            w = it["w"].copy()
            w[:, drop_m] = 0.0
            w = w / np.clip(w.sum(axis=-1, keepdims=True), 1e-8, None)
            return sigmoid(it["out_scale"] * (w * it["z"]).sum(axis=-1) + it["out_bias"])
        variants.append((f"LOO_drop_{names[m]}", _loo))

    # Also test 3-expert uniform (E1+E2+E3) and optimal grid check
    if M == 4:
        variants.append(("Uniform_E1_E2_E3", lambda it: sigmoid(it["z"][:, :3].mean(axis=-1))))
        variants.append(("Blend_50E1_20E2_20E3_10E4", lambda it: sigmoid(0.5*it["z"][:,0] + 0.2*it["z"][:,1] + 0.2*it["z"][:,2] + 0.1*it["z"][:,3])))
        variants.append(("Blend_40E1_25E2_25E3_10E4", lambda it: sigmoid(0.4*it["z"][:,0] + 0.25*it["z"][:,1] + 0.25*it["z"][:,2] + 0.1*it["z"][:,3])))

    hdr = f"{'Variant':<26} | {'Pooled':>8} | {'Macro':>8} | {'Std':>8} | {'Range':>8} | {'q95-05':>8} | {'Bot10':>7} | {'Top25':>7} | {'BCE':>7}"
    if base_stu_aucs is not None:
        hdr += f" | {'fBot10':>7} | {'fTop25':>7}"
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for vname, fn in variants:
        r = eval_variant(per_stu, fn, base_stu_aucs)
        results[vname] = r
        line = (
            f"{vname:<26} | {r['pooled']:8.6f} | {r['macro']:8.6f} | {r['std']:8.6f} | "
            f"{r['range']:8.6f} | {r['q95_05']:8.6f} | {r['bot10']:7.5f} | {r['top25']:7.5f} | {r['bce']:7.5f}"
        )
        if base_stu_aucs is not None:
            line += f" | {r['fixed_dBot10']:+7.4f} | {r['fixed_dTop25']:+7.4f}"
        print(line)

    # 2. Expert logit stats & pairwise correlations
    all_z = np.concatenate([it["z"] for it in per_stu], axis=0)  # (N_ev, M)
    all_w = np.concatenate([it["w"] for it in per_stu], axis=0)
    print("\n--- Expert Logit Calibration & Mean Gate Weight ---")
    for m in range(M):
        zm = all_z[:, m]
        wm = all_w[:, m]
        print(
            f"  {names[m]:<10}: logit mean={zm.mean():+.4f}, std={zm.std():.4f}, "
            f"gate_w mean={wm.mean():.4f}, std={wm.std():.4f}, min={wm.min():.4f}, max={wm.max():.4f}"
        )

    print("\n--- Pairwise Event-Logit Correlation Matrix ---")
    corr_z = np.corrcoef(all_z.T)
    print("           " + " ".join(f"{n:>10}" for n in names))
    for i, n in enumerate(names):
        print(f"  {n:<9}" + " ".join(f"{corr_z[i, j]:10.4f}" for j in range(M)))

    print("\n--- Pairwise Per-Student AUC Correlation Matrix (Primary N=%d) ---" % results["Learned_Gate_Mix"]["n_primary"])
    uids = sorted(results["Learned_Gate_Mix"]["aucs"].keys())
    auc_mat = np.array([[results[f"Solo_{names[m]}"]["aucs"][u] for u in uids] for m in range(M)])
    corr_auc = np.corrcoef(auc_mat)
    print("           " + " ".join(f"{n:>10}" for n in names))
    for i, n in enumerate(names):
        print(f"  {n:<9}" + " ".join(f"{corr_auc[i, j]:10.4f}" for j in range(M)))

    # 3. Oracle per-student best expert & winner counts
    best_per_stu = auc_mat.max(axis=0)
    winner_idx = auc_mat.argmax(axis=0)
    win_counts = [int((winner_idx == m).sum()) for m in range(M)]
    print(f"\n--- Per-Student Best-Expert Oracle (Upper Bound of Ideal Routing) ---")
    print(
        f"  Oracle Best-Expert Macro={best_per_stu.mean():.6f}, Std={best_per_stu.std(ddof=0):.6f}, "
        f"Range={best_per_stu.max()-best_per_stu.min():.6f}"
    )
    print("  Per-student win counts:", {names[m]: win_counts[m] for m in range(M)})

    # 4. Within-student routing flicker
    flickers = []
    for it in per_stu:
        if len(it["w"]) >= 2:
            flickers.append(np.abs(np.diff(it["w"], axis=0)).mean(axis=0))
    fl = np.mean(flickers, axis=0)
    print("\n--- Within-Student Step-to-Step Gate Flicker |w_t - w_{t-1}| ---")
    print("  " + ", ".join(f"{names[m]}={fl[m]:.5f}" for m in range(M)))


def main():
    torch.set_num_threads(8)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline_dir", default="/data/pykt-toolkit-archive/akt_moe_study/b0_akt_nips_f0_s3407")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_cfg_all = json.load(open("/root/pykt-toolkit/configs/data_config.json"))
    data_cfg = data_cfg_all["nips_task34"]
    # Load fold 0 dev students
    data_dir = "/root/pykt-toolkit/data/nips_task34"
    students = load_fold_students(data_dir, fold=0)

    # Also evaluate baseline on exact same prefix-200 for apples-to-apples comparison
    base_stu_aucs = None
    if args.baseline_dir and os.path.exists(args.baseline_dir):
        cfg = json.load(open(os.path.join(args.baseline_dir, "config.json")))
        bmodel = init_model(cfg["model_name"], cfg["model_config"], data_cfg, cfg.get("emb_type", "qid"))
        bmodel.load_state_dict(torch.load(os.path.join(args.baseline_dir, "best_model.ckpt"), map_location=device))
        bmodel.to(device)
        bmodel.eval()
        # Run prefix-200 for baseline
        b_per_stu = []
        with torch.no_grad():
            for start in range(0, len(students), 128):
                batch = students[start : start + 128]
                B = len(batch)
                L = 200
                c_t = torch.zeros((B, L), dtype=torch.long, device=device)
                q_t = torch.zeros((B, L), dtype=torch.long, device=device)
                r_t = torch.zeros((B, L), dtype=torch.long, device=device)
                valid_q = []
                for i, s in enumerate(batch):
                    exp = s["expanded"]
                    sz = min(len(exp), L)
                    q_t[i, :sz] = torch.from_numpy(exp[:sz, 0]).to(device)
                    c_t[i, :sz] = torch.from_numpy(exp[:sz, 1]).to(device)
                    r_t[i, :sz] = torch.from_numpy(exp[:sz, 2]).to(device)
                    pos_list, y_list = [], []
                    for qidx in range(1, len(s["q"])):
                        st = s["starts"][qidx]
                        if st < L:
                            pos_list.append(st)
                            y_list.append(int(s["r"][qidx]))
                    valid_q.append((pos_list, y_list))
                preds, _ = bmodel(c_t, r_t, pid_data=q_t)
                p_all = preds.cpu().numpy()
                for i, s in enumerate(batch):
                    pos_list, y_list = valid_q[i]
                    if not pos_list:
                        continue
                    pos = np.asarray(pos_list, dtype=np.int64)
                    b_per_stu.append(
                        {"uid": s["uid"], "y": np.asarray(y_list, dtype=np.float64), "p_mix": p_all[i, pos].astype(np.float64)}
                    )
        br = eval_variant(b_per_stu, lambda it: it["p_mix"])
        base_stu_aucs = br["aucs"]
        print(
            f"[BASELINE prefix-200] Pooled={br['pooled']:.6f} | Macro={br['macro']:.6f} | "
            f"Std={br['std']:.6f} | Range={br['range']:.6f} | q95-05={br['q95_05']:.6f} | "
            f"Bot10={br['bot10']:.5f} | Top25={br['top25']:.5f} | BCE={br['bce']:.5f}"
        )

    for r in args.runs:
        run_dir = r if os.path.isabs(r) else os.path.join("/data/pykt-toolkit-archive/akt_moe_study", r)
        analyze_run(run_dir, students, data_cfg, device, base_stu_aucs)


if __name__ == "__main__":
    main()
