"""Unified checkpoint evaluation, EquiKT v3 tower decomposition, calibrated logit ensemble, and paired CI auditor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from torch.utils.data import DataLoader

from pykt.models.equikt_v3 import EquiKTv3, load_equikt_checkpoint
from pykt.models.equikt_v4 import EquiKTv4
from scripts.equikt.data import (
    CanonicalWindowEvalDataset,
    FullSequenceEvalDataset,
    collate_full_sequences,
    load_dataset_config,
    parse_quelevel_csv,
)
from scripts.equikt.metrics import (
    compare_paired,
    format_metrics_line,
    summarize_predictions,
)


@torch.no_grad()
def predict_checkpoint(
    ckpt_path: Path,
    dataset_name: str,
    split: str,
    fold: Optional[int] = None,
    proto: str = "window",
    device: str = "cuda",
    batch_size: int = 256,
    decompose_v3: bool = False,
) -> Dict[str, Any]:
    model, cfg, ckpt = load_equikt_checkpoint(str(ckpt_path), map_location=device)
    dcfg = load_dataset_config(dataset_name)
    dpath = Path(dcfg["dpath"])
    if split == "val":
        assert fold is not None, "fold required for split=val"
        recs, _ = parse_quelevel_csv(dpath / "train_valid_quelevel.csv", cfg.max_concepts, folds={fold})
    elif split == "test":
        recs, _ = parse_quelevel_csv(dpath / "test_quelevel.csv", cfg.max_concepts, folds=None)
    else:
        raise ValueError(f"Unknown split: {split}")

    use_amp = device == "cuda"
    is_v3 = isinstance(model, EquiKTv3) and decompose_v3
    is_v4 = isinstance(model, EquiKTv4) and decompose_v3
    do_decomp = is_v3 or is_v4

    all_u, all_qidx, all_y, all_p = [], [], [], []
    all_t1, all_t2, all_t3, all_t4, all_avg, all_w, all_gamma = [], [], [], [], [], [], []

    if proto == "window":
        ds = CanonicalWindowEvalDataset(recs, cfg.max_concepts, window_len=200)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device == "cuda"))
        for batch in loader:
            q = batch["q"].to(device, non_blocking=True)
            c = batch["c"].to(device, non_blocking=True)
            r = batch["r"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                outs = model(q, c, r, t, valid)
            sm = batch["smask"].numpy()
            b_idx, t_idx = np.where(sm)
            if len(b_idx) == 0:
                continue
            all_u.append(batch["uid"].numpy()[b_idx])
            all_qidx.append(batch["qidx"].numpy()[b_idx, t_idx])
            all_y.append(batch["r"][:, 1:].numpy()[b_idx, t_idx])
            all_p.append(outs["probs"].float().cpu().numpy()[b_idx, t_idx])
            if do_decomp:
                all_t1.append(outs["tower1"]["probs"].float().cpu().numpy()[b_idx, t_idx])
                all_t2.append(outs["tower2"]["probs"].float().cpu().numpy()[b_idx, t_idx])
                if is_v3:
                    all_avg.append(torch.sigmoid(outs["branches"]["avg50"]).float().cpu().numpy()[b_idx, t_idx])
                    all_w.append(outs["alpha"].float().cpu().numpy()[b_idx, t_idx])
                else:
                    if "tower3" in outs:
                        all_t3.append(outs["tower3"]["probs"].float().cpu().numpy()[b_idx, t_idx])
                    if "tower4" in outs:
                        all_t4.append(outs["tower4"]["probs"].float().cpu().numpy()[b_idx, t_idx])
                    all_avg.append(torch.sigmoid(outs["branches"]["avg_uniform"]).float().cpu().numpy()[b_idx, t_idx])
                    all_w.append(outs["weights"].float().cpu().numpy()[b_idx, t_idx])
                    all_gamma.append(outs["gamma"].float().cpu().numpy()[b_idx, t_idx])
    else:
        ds = FullSequenceEvalDataset(recs, cfg.max_concepts)
        loader = DataLoader(
            ds,
            batch_size=min(32, batch_size),
            shuffle=False,
            collate_fn=lambda b: collate_full_sequences(b, cfg.max_concepts),
        )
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
            t1_p = outs["tower1"]["probs"].float().cpu().numpy() if do_decomp else None
            t2_p = outs["tower2"]["probs"].float().cpu().numpy() if do_decomp else None
            t3_p = outs["tower3"]["probs"].float().cpu().numpy() if (is_v4 and "tower3" in outs) else None
            t4_p = outs["tower4"]["probs"].float().cpu().numpy() if (is_v4 and "tower4" in outs) else None
            avg_key = "avg50" if is_v3 else "avg_uniform"
            avg_p = torch.sigmoid(outs["branches"][avg_key]).float().cpu().numpy() if do_decomp else None
            w_p = (
                outs["alpha"].float().cpu().numpy()
                if is_v3
                else (outs["weights"].float().cpu().numpy() if is_v4 else None)
            )
            g_p = outs["gamma"].float().cpu().numpy() if is_v4 else None
            for b in range(len(uids)):
                m = sm[b]
                n = int(m.sum())
                if n == 0:
                    continue
                all_u.append(np.full(n, uids[b], dtype=np.int64))
                all_qidx.append(qidx[b][m])
                all_y.append(y_shft[b][m])
                all_p.append(probs[b][m])
                if do_decomp:
                    all_t1.append(t1_p[b][m])
                    all_t2.append(t2_p[b][m])
                    if t3_p is not None:
                        all_t3.append(t3_p[b][m])
                    if t4_p is not None:
                        all_t4.append(t4_p[b][m])
                    all_avg.append(avg_p[b][m])
                    all_w.append(w_p[b][m])
                    if g_p is not None:
                        all_gamma.append(g_p[b][m])

    u = np.concatenate(all_u)
    qidx_arr = np.concatenate(all_qidx)
    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    order = np.lexsort((qidx_arr, u))
    out: Dict[str, Any] = {
        "uids": u[order],
        "qidx": qidx_arr[order],
        "trues": y[order],
        "preds": p[order],
        "config": cfg.to_dict(),
    }
    if do_decomp:
        out["tower1_preds"] = np.concatenate(all_t1)[order]
        out["tower2_preds"] = np.concatenate(all_t2)[order]
        if all_t3:
            out["tower3_preds"] = np.concatenate(all_t3)[order]
        if all_t4:
            out["tower4_preds"] = np.concatenate(all_t4)[order]
        out["avg_preds"] = np.concatenate(all_avg)[order]
        if is_v3:
            out["alpha"] = np.concatenate(all_w)[order]
        else:
            out["weights"] = np.concatenate(all_w, axis=0)[order]
            out["gamma"] = np.concatenate(all_gamma)[order]
    return out


def load_pred_file(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix == ".npz":
        d = np.load(path)
        return d["uids"], d["qidx"], d["trues"], d["preds"]
    # Support intern's TSV/CSV prediction files (orirow/uid, qidx, trues, preds/late_mean)
    sep = "\t" if path.suffix == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    u_col = next(c for c in ["uids", "uid", "orirow"] if c in df.columns)
    y_col = next(c for c in ["trues", "y_true", "response", "r"] if c in df.columns)
    p_col = next(c for c in ["preds", "late_mean", "y_pred", "pred"] if c in df.columns)
    q_col = next((c for c in ["qidx", "step", "pos"] if c in df.columns), None)
    u = df[u_col].to_numpy(dtype=np.int64)
    y = df[y_col].to_numpy(dtype=np.float64)
    p = df[p_col].to_numpy(dtype=np.float64)
    if q_col is not None:
        qidx = df[q_col].to_numpy(dtype=np.int64)
        order = np.lexsort((qidx, u))
        return u[order], qidx[order], y[order], p[order]
    return u, np.arange(len(u), dtype=np.int64), y, p


def logit_blend(preds_list: List[np.ndarray], weights: Optional[List[float]] = None) -> np.ndarray:
    if weights is None:
        weights = [1.0 / len(preds_list)] * len(preds_list)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    z = np.zeros_like(preds_list[0], dtype=np.float64)
    for wi, pi in zip(w, preds_list):
        z += wi * logit(np.clip(pi.astype(np.float64), 1e-6, 1.0 - 1e-6))
    return expit(z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None, help="Checkpoint .pt path to evaluate")
    ap.add_argument("--dataset", type=str, default="nips_task34")
    ap.add_argument("--split", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--proto", type=str, default="window", choices=["window", "full"])
    ap.add_argument("--decompose_v3", action="store_true")
    ap.add_argument("--save_npz", type=Path, default=None)
    ap.add_argument("--save_json", type=Path, default=None)
    ap.add_argument("--ensemble_npzs", type=Path, nargs="+", default=None)
    ap.add_argument("--weights", type=float, nargs="+", default=None)
    ap.add_argument("--baseline_preds", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    out_report: Dict[str, Any] = {}
    if args.ckpt is not None:
        pred_dict = predict_checkpoint(
            args.ckpt,
            args.dataset,
            args.split,
            fold=args.fold,
            proto=args.proto,
            device=args.device,
            batch_size=args.batch_size,
            decompose_v3=args.decompose_v3,
        )
        u, qidx, y, p = pred_dict["uids"], pred_dict["qidx"], pred_dict["trues"], pred_dict["preds"]
        summary, df_r4, df_raw = summarize_predictions(u, y, p)
        print(format_metrics_line(f"{args.ckpt.parent.name} [{args.split}/{args.proto}]", summary))
        out_report["summary"] = summary

        if "tower1_preds" in pred_dict:
            s_t1, df_t1, _ = summarize_predictions(u, y, pred_dict["tower1_preds"])
            s_t2, df_t2, _ = summarize_predictions(u, y, pred_dict["tower2_preds"])
            s_avg, _, _ = summarize_predictions(u, y, pred_dict["avg_preds"])
            print(format_metrics_line("  -> Tower 1 (Implicit GRU)", s_t1))
            print(format_metrics_line("  -> Tower 2 (Explicit EquiKT)", s_t2))
            out_report["tower1"] = s_t1
            out_report["tower2"] = s_t2

            m_t1 = df_t1[df_t1["primary"]]["auc"].to_numpy()
            m_t2 = df_t2[df_t2["primary"]]["auc"].to_numpy()
            corr12 = float(np.corrcoef(m_t1, m_t2)[0, 1])

            if "tower3_preds" in pred_dict:
                t3_mode = "akt" if pred_dict["config"].get("arch_mode") == "equikt_v4_quad" else pred_dict["config"].get("tri_t3_mode", "t3")
                s_t3, df_t3, _ = summarize_predictions(u, y, pred_dict["tower3_preds"])
                print(format_metrics_line(f"  -> Tower 3 ({t3_mode})", s_t3))
                out_report["tower3"] = s_t3
                m_t3 = df_t3[df_t3["primary"]]["auc"].to_numpy()
                corr13 = float(np.corrcoef(m_t1, m_t3)[0, 1])
                corr23 = float(np.corrcoef(m_t2, m_t3)[0, 1])
                if "tower4_preds" in pred_dict:
                    s_t4, df_t4, _ = summarize_predictions(u, y, pred_dict["tower4_preds"])
                    print(format_metrics_line("  -> Tower 4 (mamba)", s_t4))
                    out_report["tower4"] = s_t4
                    m_t4 = df_t4[df_t4["primary"]]["auc"].to_numpy()
                    corr14 = float(np.corrcoef(m_t1, m_t4)[0, 1])
                    corr24 = float(np.corrcoef(m_t2, m_t4)[0, 1])
                    corr34 = float(np.corrcoef(m_t3, m_t4)[0, 1])
                    print(
                        f"  -> Student AUC corrs: T1-T2={corr12:.4f} | T1-T3={corr13:.4f} | T2-T3={corr23:.4f} | "
                        f"T1-T4={corr14:.4f} | T2-T4={corr24:.4f} | T3-T4={corr34:.4f}"
                    )
                    out_report["tower_student_auc_corr"] = {
                        "t1_t2": corr12, "t1_t3": corr13, "t2_t3": corr23,
                        "t1_t4": corr14, "t2_t4": corr24, "t3_t4": corr34,
                    }
                else:
                    print(f"  -> Student AUC corrs: T1-T2={corr12:.4f} | T1-T3={corr13:.4f} | T2-T3={corr23:.4f}")
                    out_report["tower_student_auc_corr"] = {"t1_t2": corr12, "t1_t3": corr13, "t2_t3": corr23}
            else:
                out_report["tower_student_auc_corr"] = corr12

            print(format_metrics_line("  -> Uniform Logit Avg", s_avg))
            out_report["avg_uniform"] = s_avg

            if "alpha" in pred_dict:
                alp = pred_dict["alpha"]
                print(
                    f"  -> Tower1-Tower2 student AUC corr={corr12:.4f} | "
                    f"alpha mean={alp.mean():.4f} std={alp.std():.4f} p05={np.percentile(alp,5):.4f} p95={np.percentile(alp,95):.4f}"
                )
                out_report["alpha_stats"] = {
                    "mean": float(alp.mean()),
                    "std": float(alp.std()),
                    "p05": float(np.percentile(alp, 5)),
                    "p95": float(np.percentile(alp, 95)),
                }
            elif "weights" in pred_dict:
                w = pred_dict["weights"]
                g = pred_dict["gamma"]
                w_means = [float(w[:, i].mean()) for i in range(w.shape[1])]
                w_stds = [float(w[:, i].std()) for i in range(w.shape[1])]
                print(
                    f"  -> Weights mean={[round(x, 4) for x in w_means]} std={[round(x, 4) for x in w_stds]} | "
                    f"gamma mean={g.mean():.4f} std={g.std():.4f} p95={np.percentile(g,95):.4f}"
                )
                out_report["weight_stats"] = {"mean": w_means, "std": w_stds}
                out_report["gamma_stats"] = {
                    "mean": float(g.mean()),
                    "std": float(g.std()),
                    "p95": float(np.percentile(g, 95)),
                }

        if args.save_npz is not None:
            args.save_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save_npz, uids=u, qidx=qidx, trues=y, preds=p)

    elif args.ensemble_npzs is not None:
        loaded = [load_pred_file(fp) for fp in args.ensemble_npzs]
        u, qidx, y = loaded[0][0], loaded[0][1], loaded[0][2]
        for i, (ui, qi, yi, _) in enumerate(loaded[1:], start=1):
            assert np.array_equal(u, ui) and np.array_equal(y, yi), f"Alignment mismatch in input #{i}"
        p = logit_blend([x[3] for x in loaded], args.weights)
        summary, df_r4, df_raw = summarize_predictions(u, y, p)
        print(format_metrics_line(f"LogitEnsemble(n={len(loaded)})", summary))
        out_report["summary"] = summary
        if args.save_npz is not None:
            args.save_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save_npz, uids=u, qidx=qidx, trues=y, preds=p)
    else:
        raise ValueError("Provide either --ckpt or --ensemble_npzs")

    if args.baseline_preds is not None:
        bu, bq, by, bp = load_pred_file(args.baseline_preds)
        assert len(bu) == len(u) and np.array_equal(bu, u) and np.array_equal(by, y), (
            f"Baseline alignment mismatch: {len(bu)} vs {len(u)}"
        )
        bsum, bdf_r4, _ = summarize_predictions(bu, by, bp)
        print(format_metrics_line(f"Baseline ({args.baseline_preds.name})", bsum))
        paired = compare_paired(bsum, bdf_r4, summary, df_r4)
        print("Paired Delta (New - Base):", json.dumps(paired, indent=2))
        out_report["baseline"] = bsum
        out_report["paired_vs_baseline"] = paired

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(out_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
