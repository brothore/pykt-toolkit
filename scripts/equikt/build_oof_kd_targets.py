"""Merge strictly train-fold-only sub-fold OOF teacher predictions into a verified leak-free KD target file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, "/root/pykt-toolkit")
from scripts.equikt.data import load_dataset_config, parse_quelevel_csv
from scripts.equikt.metrics import format_metrics_line, summarize_predictions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--forbid_fold", type=int, required=True, help="True DEV fold that MUST have 0 uid overlap")
    ap.add_argument(
        "--subfold_groups",
        type=str,
        nargs="+",
        required=True,
        help="One entry per subfold; comma-separated dirs if blending multiple teacher archs on that subfold",
    )
    ap.add_argument("--proto", type=str, default="window", choices=["window", "full"])
    ap.add_argument("--out_npz", type=Path, required=True)
    args = ap.parse_args()

    dcfg = load_dataset_config(args.dataset)
    dpath = Path(dcfg["dpath"])
    forbid_recs, _ = parse_quelevel_csv(dpath / "train_valid_quelevel.csv", dcfg["max_concepts"], folds={args.forbid_fold})
    test_recs, _ = parse_quelevel_csv(dpath / "test_quelevel.csv", dcfg["max_concepts"], folds=None)
    forbid_uids = {int(r["uid"]) for r in forbid_recs}
    test_uids = {int(r["uid"]) for r in test_recs}

    fname = "val_window_preds.npz" if args.proto == "window" else "val_full_preds.npz"
    all_u, all_qidx, all_y, all_z = [], [], [], []
    seen_uids: set = set()

    for grp in args.subfold_groups:
        dirs = [Path(p.strip()) for p in grp.split(",") if p.strip()]
        assert len(dirs) >= 1
        d0 = np.load(dirs[0] / fname)
        u0, q0, y0 = d0["uids"].astype(np.int64), d0["qidx"].astype(np.int64), d0["trues"].astype(np.int64)
        z_sum = logit(np.clip(d0["preds"].astype(np.float64), 1e-5, 1.0 - 1e-5))
        for dpath_i in dirs[1:]:
            di = np.load(dpath_i / fname)
            assert np.array_equal(u0, di["uids"]), f"UID mismatch in {dpath_i}"
            assert np.array_equal(q0, di["qidx"]), f"qidx mismatch in {dpath_i}"
            assert np.array_equal(y0, di["trues"]), f"trues mismatch in {dpath_i}"
            z_sum += logit(np.clip(di["preds"].astype(np.float64), 1e-5, 1.0 - 1e-5))
        z_avg = (z_sum / float(len(dirs))).astype(np.float32)

        grp_uids = set(np.unique(u0).tolist())
        assert len(grp_uids & seen_uids) == 0, f"Subfold UID overlap detected in {grp}!"
        assert len(grp_uids & forbid_uids) == 0, f"DATA LEAKAGE BLOCKED: forbid_fold {args.forbid_fold} uids in {grp}!"
        assert len(grp_uids & test_uids) == 0, f"DATA LEAKAGE BLOCKED: test uids in {grp}!"
        seen_uids |= grp_uids

        all_u.append(u0)
        all_qidx.append(q0)
        all_y.append(y0)
        all_z.append(z_avg)

    u = np.concatenate(all_u)
    qidx = np.concatenate(all_qidx)
    y = np.concatenate(all_y)
    z = np.concatenate(all_z)
    order = np.lexsort((qidx, u))
    u, qidx, y, z = u[order], qidx[order], y[order], z[order]
    p = expit(z.astype(np.float64)).astype(np.float32)

    s, _, _ = summarize_predictions(u, y, p)
    print(format_metrics_line(f"Verified Leak-Free OOF Teacher ({len(seen_uids)} students)", s))
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, uids=u, qidx=qidx, trues=y, preds=p, logits=z)
    meta = {
        "dataset": args.dataset,
        "forbid_fold": args.forbid_fold,
        "proto": args.proto,
        "n_students": len(seen_uids),
        "n_events": int(len(u)),
        "subfold_groups": args.subfold_groups,
        "oof_metrics": s,
    }
    args.out_npz.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"Saved leak-free OOF teacher targets -> {args.out_npz}")


if __name__ == "__main__":
    main()
