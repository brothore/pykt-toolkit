"""Prepare the preregistered Nips fold 1 clock blend for the fairness report."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["orirow", "qidx"]
IDENTITY = ["late_trues", "questions", "concepts"]
SPECS = {
    "baseline": ("nips_fold1_20261126/baseline", "原生双 GRU"),
    "projected_clock": ("gru_clock_20261205/projected_clock", "作答前步速外推"),
    "history_clock": ("gru_clock_20261205/history_clock", "已完成作答的历史时钟"),
    "familiar_length": ("non_time_20261205/familiar_length", "全历史长度路由两个读出"),
}


def read_arm(archive, location):
    group, arm = location.split("/")
    root = archive / f"cross_model_dispersion_{group}" / arm
    results = root / "all_results.json"
    meta = json.loads(results.read_text())
    if [meta[k] for k in ("dataset", "fold", "split", "seed")] != [
        "nips_task34", 1, "development", 3407
    ]:
        raise ValueError(f"Unexpected evaluation scope: {results}")
    predictions = root / "validation_raw/window_predictions.tsv"
    if hashlib.sha256(predictions.read_bytes()).hexdigest() != meta["predictions_sha256"]:
        raise ValueError(f"Unexpected prediction digest: {predictions}")
    frame = pd.read_csv(
        predictions, sep="\t", dtype={"questions": str, "concepts": str},
        float_precision="round_trip",
    ).set_index(KEYS, verify_integrity=True).sort_index()
    if not frame["late_trues"].isin([0, 1]).all() or not frame["late_mean"].between(0, 1).all():
        raise ValueError(f"Invalid score or label: {predictions}")
    return results, meta, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--raw-sequences", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    args.archive = args.archive.resolve()
    out.mkdir(parents=True, exist_ok=True)
    arms = {name: read_arm(args.archive, spec[0]) for name, spec in SPECS.items()}
    anchor = arms["projected_clock"][2]
    trials = []
    comparisons = []
    raw_outputs = {}

    def publish(name, description, raw, epochs, selected, source=None, expected=None):
        frame = anchor[IDENTITY].copy()
        frame["late_mean"] = [round(float(score), 4) for score in raw]
        filename = out / f"{name}.tsv"
        frame.to_csv(filename, sep="\t")
        raw_outputs[name] = np.asarray(raw)
        trial = dict(id=name, model="qikt_mamba", family="QIKT 双 GRU",
                     description=description, epochs=epochs, selected_epoch=selected,
                     seed=3407, predictions=str(filename))
        if source is not None:
            trial.update(all_results_json=str(source), expected_metrics=expected)
        trials.append(trial)

    for name, (source, meta, frame) in arms.items():
        if not anchor[IDENTITY].equals(frame[IDENTITY]):
            raise ValueError(f"Target keys, labels, questions or KCs differ: {name}")
        primary = meta["cohorts"]["primary_20_5"]
        publish(name, SPECS[name][1], frame["late_mean"], meta["completed_epochs"],
                meta["selected_epoch"], source, dict(
                    pooled_auc=meta["windowauclate_mean"], primary_n=primary["N"],
                    macro_auc=primary["mean"], std_ddof0=primary["std"], range=primary["range"],
                ))

    for partner in ("familiar_length", "history_clock", "baseline"):
        name = f"blend_{partner}"
        raw = 0.75 * anchor["late_mean"] + 0.25 * arms[partner][2]["late_mean"]
        publish(name, f"步速外推 75% 加{SPECS[partner][1]} 25%", raw, 0, None)
        for reference in ("projected_clock", partner):
            comparisons.append(dict(id=f"{name}_vs_{reference}", baseline=reference,
                                    candidate=name, evidence_kind="fixed_prediction_blend"))

    np.savez_compressed(out / "raw_scores.npz", **raw_outputs)
    manifest = dict(
        title="Nips 开发 · 作答前双 GRU 固定融合",
        scope=dict(dataset="nips_task34", fold=1, split="development", evaluation_unit="question",
                   context="原始逐题滑窗，上限 200 题，先融合再 round4", target_policy="exclude_first",
                   target_keys=KEYS, min_targets=20, min_minority=5),
        raw_sequences=str(args.raw_sequences.resolve()), train_folds=[0, 2, 3, 4], eval_folds=[1],
        trials=trials, sections=[dict(title="固定概率融合", baseline="projected_clock",
                                      trials=[trial["id"] for trial in trials], comparisons=comparisons)],
        method_notes=["本轮要求同时超过两个组成模型的四项指标。模板附带弱强组诊断。",
                      "融合的训练轮次为零。各组成模型的训练和选中轮次另列。"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
