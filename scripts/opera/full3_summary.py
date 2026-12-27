"""Compare equivalent fold 0 development predictions, retaining partial-run status."""

import time

from full3_stage import F, R, compare, read, write


def report():
    runs = {
        "id": R / "runs/dev-id",
        "frozen-text": R / "v4/runs/frozen",
        "text": R / "v4/runs/text",
    }
    runs.update({k: F / "runs" / k for k in ("qwen", "flash", "flash-frozen")})
    result = dict(
        time=time.time(), metrics={}, comparisons={}, unavailable=[], coverage={}
    )
    for tag, d in runs.items():
        val = d / "validation_window"
        p = val / "all_results.json"
        if not p.exists():
            result["unavailable"].append(tag)
            continue
        rec = read(p)
        result["metrics"][tag] = {
            k: rec[k]
            for k in [
                "split",
                "epochs",
                "best_epoch",
                "windowauclate_mean",
                "acc",
                "macro",
                "std",
                "span",
                "students",
                "targets",
                "two_class",
                "single_class",
                "single_targets",
                "single_brier",
                "low",
                "high",
            ]
        }
        for ref in ("id", "text", "qwen", "flash"):
            baseline = runs[ref] / "validation_window"
            if ref == tag or not (baseline / "all_results.json").exists():
                continue
            result["comparisons"][f"{tag}_vs_{ref}"] = {
                k: v for k, v in compare(baseline, val).items() if k != "students"
            }
    for tag in ["qwen", "flash"]:
        p = F / tag / "validated/audit.json"
        if p.exists():
            v = read(p)
            result["coverage"][tag] = dict(
                raw=v["raw_valid"],
                coverage=v["coverage"],
                repairs=len(v["repairs"]),
                missing=len(v["missing"]),
                flagged=len(v["flags"]),
            )
    return result


if __name__ == "__main__":
    write(F / "comparison.json", report())
