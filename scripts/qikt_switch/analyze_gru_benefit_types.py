#!/usr/bin/env python3
"""Post-hoc weak-sequence benefit/degradation analysis (read-only, dev split)."""
import argparse
import csv
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

FEATURES = ["correctness_posthoc", "switch_rate_posthoc", "rare_question_fraction",
            "distinct_kcs", "mean_prefix_kc_support", "mean_log_gap",
            "large_gap_fraction", "multikc_fraction"]
MIN_N, MIN_MINORITY, WEAK_FRACTION = 20, 5, 0.20
BOOTSTRAP, SEED, EPS = 500, 42, 1e-12


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        required = {"orirow", "n", "minority", "baseline_auc", "delta", *FEATURES}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: missing columns {sorted(missing)}")
        rows, total = [], 0
        for raw in reader:
            total += 1
            if int(float(raw["n"])) < MIN_N or int(float(raw["minority"])) < MIN_MINORITY:
                continue
            row = {k: raw[k] for k in required}
            row["orirow"] = str(int(float(raw["orirow"])))
            row["n"], row["minority"] = int(float(raw["n"])), int(float(raw["minority"]))
            for key in ("baseline_auc", "delta", *FEATURES):
                row[key] = float(raw[key])
            rows.append(row)
    rows.sort(key=lambda r: (r["baseline_auc"], int(r["orirow"])))
    return rows, total

def counts(rows):
    up = sum(r["delta"] > EPS for r in rows)
    down = sum(r["delta"] < -EPS for r in rows)
    return {"N": len(rows), "improved": up, "worsened": down, "tied": len(rows) - up - down}

def mean(values):
    return sum(values) / len(values) if values else None

def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap_ci(values, rng):
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP)]
    return percentile(means, 0.025), percentile(means, 0.975)


def terciles(rows, feature):
    valid = [r for r in rows if math.isfinite(r[feature])]
    if not valid:
        return []
    values = [r[feature] for r in valid]
    q1, q2 = percentile(values, 1/3), percentile(values, 2/3)
    # Equal feature values must not be split into invented groups by UID.
    groups = [("low", [r for r in valid if r[feature] <= q1]),
              ("mid", [r for r in valid if q1 < r[feature] <= q2]),
              ("high", [r for r in valid if r[feature] > q2])]
    return [(name, part) for name, part in groups if part]


def analyze(path, rng):
    rows, total = load(path)
    weak = rows[: math.ceil(WEAK_FRACTION * len(rows))]
    out = {"total_rows": total, "main_rows": len(rows), "weak_rows": len(weak),
           "counts_main": counts(rows), "counts_weak": counts(weak), "terciles": {}}
    for feature in FEATURES:
        entries = []
        for name, part in terciles(weak, feature):
            vals = [r["delta"] for r in part]
            lo, hi = bootstrap_ci(vals, rng) if len(part) >= 20 else (None, None)
            entries.append({"group": name, "N": len(part), "small": len(part) < 20,
                            "value_min": min(r[feature] for r in part),
                            "value_max": max(r[feature] for r in part),
                            "mean_delta": mean(vals),
                            "benefit_rate": sum(v > EPS for v in vals) / len(vals),
                            "ci95_low": lo, "ci95_high": hi})
        out["terciles"][feature] = entries
    benefit = [r for r in weak if r["delta"] > EPS]
    harm = [r for r in weak if r["delta"] < -EPS]
    out["feature_compare"] = {
        f: {"benefit_mean": mean([r[f] for r in benefit if math.isfinite(r[f])]),
            "harm_mean": mean([r[f] for r in harm if math.isfinite(r[f])]),
            "benefit_n": len(benefit), "harm_n": len(harm)}
        for f in FEATURES}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf2", type=Path, required=True)
    ap.add_argument("--rf3", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("logs/gru_benefit_types_20261118"))
    args = ap.parse_args()
    for path in (args.rf2, args.rf3):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    result = {"meta": {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "thresholds": {"min_n": MIN_N, "min_minority": MIN_MINORITY,
                       "weak_fraction": WEAK_FRACTION, "bootstrap": BOOTSTRAP,
                       "seed": SEED, "tie_eps": EPS},
        "scope": "nips_task34 fold0 development; post-hoc diagnostics only"},
        "inputs": {}, "analysis": {}}
    for label, path in (("RF_r2", args.rf2), ("RF_r3", args.rf3)):
        result["inputs"][label] = {"path": str(path.resolve()), "sha256": sha256(path)}
        result["analysis"][label] = analyze(path, rng)
    (args.out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "group_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "feature", "group", "N", "small", "value_min", "value_max",
                    "mean_delta", "benefit_rate", "ci95_low", "ci95_high"])
        for label in ("RF_r2", "RF_r3"):
            for feature, entries in result["analysis"][label]["terciles"].items():
                for g in entries:
                    w.writerow([label, feature, g["group"], g["N"], g["small"],
                                g["value_min"], g["value_max"], g["mean_delta"],
                                g["benefit_rate"], g["ci95_low"], g["ci95_high"]])
    with (args.out / "counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "subset", "N", "improved", "worsened", "tied"])
        for label in ("RF_r2", "RF_r3"):
            for subset in ("main", "weak"):
                c = result["analysis"][label][f"counts_{subset}"]
                w.writerow([label, subset, c["N"], c["improved"], c["worsened"], c["tied"]])
    if any(v["main_rows"] != 773 or v["weak_rows"] != 155 for v in result["analysis"].values()):
        raise ValueError("Unexpected cohort; do not publish")
    print(json.dumps({k: v["counts_weak"] for k, v in result["analysis"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
