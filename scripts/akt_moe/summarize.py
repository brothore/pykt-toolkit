"""Summarize all completed AKT-MoE study runs into a clean comparison table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_runs(root: Path) -> List[Dict[str, Any]]:
    rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        dev_path = d / "dev_metrics.json"
        if not dev_path.exists():
            continue
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        dev = json.loads(dev_path.read_text())
        test = json.loads((d / "test_metrics.json").read_text()) if (d / "test_metrics.json").exists() else None
        rows.append({"name": d.name, "cfg": cfg, "dev": dev, "test": test})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/data/pykt-toolkit-archive/akt_moe_study"))
    args = p.parse_args()

    rows = load_runs(args.root)
    if not rows:
        print("No completed runs found.")
        return

    print(
        f"{'Run':34s} | {'Model':7s} | {'Params':7s} | {'Ep':4s} | "
        f"{'Overall':8s} | {'Macro':8s} | {'Std':8s} | {'Range':8s} | {'TrimR':8s} | "
        f"{'q95-05':8s} | {'Bot10':7s} | {'Top25':7s} | {'BCE':7s} | {'4Pass':5s}"
    )
    print("-" * 155)
    for r in rows:
        dev = r["dev"]
        pr = dev["primary_raw"]
        ep = dev.get("training", {}).get("selected_epoch", "-")
        pb = dev.get("paired_vs_baseline", {})
        pass4 = "YES" if pb.get("all_four_targets_pass") else ("BASE" if not pb else "no")
        print(
            f"{r['name']:34s} | {r['cfg'].get('model_name','?'):7s} | {dev.get('n_params',0):7,d} | {str(ep):>4s} | "
            f"{dev['pooled_auc_raw']:.6f} | {pr['macro_auc']:.6f} | {pr['std_ddof0']:.6f} | {pr['range']:.6f} | "
            f"{pr['range_without_min_and_max']:.6f} | {pr['q95_minus_q05']:.6f} | "
            f"{pr['bottom10_mean']:.5f} | {pr['top25_mean']:.5f} | {dev['bce']:.5f} | {pass4:5s}"
        )


if __name__ == "__main__":
    main()
