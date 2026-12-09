"""Audit development caches and prepare fixed AKT/QIKT blends for paired reporting."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/akt_moe"))
from eval_strict import evaluate_strict_questions

KEYS = ["orirow", "qidx"]
IDENTITY = ["late_trues", "questions", "concepts"]
SEED = 3407


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_ids(text):
    return ",".join(map(str, sorted(set(map(int, str(text).replace("_", ",").split(","))))))


def prepare_fold(archive, raw_path, out, fold):
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(raw_path).query("fold == @fold")
    expected = []
    for row in raw.itertuples():
        values = [row.questions.split(","), row.concepts.split(","), row.responses.split(",")]
        if len({len(v) for v in values}) != 1:
            raise ValueError(f"Unaligned raw sequence {row.uid}")
        expected.extend((row.uid, i, int(y), q, canonical_ids(c))
                        for i, (q, c, y) in enumerate(zip(*values)) if i)
    target = pd.DataFrame(expected, columns=KEYS + IDENTITY).set_index(KEYS).sort_index()
    if not target.index.is_unique:
        raise ValueError("Duplicate raw targets")
    factory = importlib.import_module("pykt.models.init_model")
    factory.device = "cpu"
    data_cfg = json.loads((ROOT / "configs/data_config.json").read_text())["nips_task34"]
    audit = {"raw_sequences_sha256": sha(raw_path), "source_sha256": sha(Path(__file__))}
    trials, scores, comparisons = [], {}, []

    def register(name, model, description, predicted, evidence, stats=None, results=None):
        if not predicted.between(0, 1).all():
            raise ValueError(f"Invalid probabilities: {name}")
        scores[name] = predicted
        frame = target.copy()
        frame["late_mean"] = [round(float(value), 4) for value in predicted]
        dest = out / f"{name}.tsv"
        frame.to_csv(dest, sep="\t")
        item = dict(id=name, model=model, family=model, description=description, seed=SEED,
                    epochs=stats["completed_epochs"] if stats else 0,
                    selected_epoch=stats["selected_epoch"] if stats else None,
                    predictions=str(dest), evidence_files=[str(p) for p in evidence])
        if results:
            metric = json.loads(results.read_text())["windowauclate_mean"]
            if abs(roc_auc_score(frame.late_trues, frame.late_mean) - metric) > 1e-12:
                raise ValueError(f"Cached QIKT round4 AUC differs: {name}")
            item["all_results_json"] = str(results)
        trials.append(item)

    akt_dir = archive / "akt_moe_study"
    for name, directory in {
        "akt": f"b0_akt_nips_f{fold}_s3407",
        "akt_v3": "v3b_peer3_e1std_s3407" if fold == 0 else "champ_v3_nips_f1_s3407",
    }.items():
        path = akt_dir / directory
        config_file, ckpt, cache, stats_file, metrics = (
            path / filename for filename in ("config.json", "best_model.ckpt", "dev_preds.npz",
                                             "training_stats.json", "dev_metrics.json"))
        cfg = json.loads(config_file.read_text())
        if (cfg["dataset"], cfg["fold"], cfg["seed"]) != ("nips_task34", fold, SEED):
            raise ValueError(f"Invalid AKT cache scope: {path}")
        with np.load(cache) as saved:
            frame = pd.DataFrame({k: saved[k] for k in KEYS + ["late_trues", "late_mean"]})
        frame = frame.set_index(KEYS).sort_index()
        if not target.index.equals(frame.index) or not np.array_equal(target.late_trues, frame.late_trues):
            raise ValueError(f"AKT keys or labels differ: {path}")
        model = factory.init_model(cfg["model_name"], cfg["model_config"], data_cfg, cfg.get("emb_type", "qid"))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        sample = raw[raw.concepts.str.contains("_", regex=False) & (raw.questions.str.count(",") >= 210)].head(3)
        if len(sample) != 3:
            raise ValueError("Required three long multi-KC windows")
        recomputed, _ = evaluate_strict_questions(model, sample, torch.device("cpu"), batch_size=32, collect_moe_diag=False)
        replay = recomputed.set_index(KEYS).sort_index()
        saved_sample = frame.loc[replay.index]
        np.testing.assert_array_equal(replay.late_trues, saved_sample.late_trues)
        # A cross-device replay checks cache association; it does not certify
        # identical scores after quantization.
        np.testing.assert_allclose(replay.late_mean, saved_sample.late_mean, rtol=0, atol=5e-4)
        audit[name] = dict(sample_events=len(replay), sample_max_delta=float(
            (replay.late_mean - saved_sample.late_mean).abs().max()),
            hashes={str(p): sha(p) for p in (config_file, ckpt, cache, stats_file, metrics)})
        desc = "原生 AKT" if name == "akt" else "AKTMoE-V3 三路时序专家"
        register(name, cfg["model_name"], desc, frame.late_mean.astype("float64"),
                 (config_file, cache, stats_file, metrics), json.loads(stats_file.read_text()))
        audit[name]["cached_round4_delta"] = float(
            roc_auc_score(frame.late_trues, [round(float(x), 4) for x in frame.late_mean])
            - json.loads(metrics.read_text())["windowauclate_mean_r4"])

    old = archive / "gru_temporal_history_clock_20261122_r2/history_clock"
    new = archive / "cross_model_dispersion_gru_clock_20261205"
    anchors = {"history": (old, old / "validation_window/all_results.json")} if fold == 0 else {
        "history": (new / "history_clock", new / "history_clock/all_results.json"),
        "projected": (new / "projected_clock", new / "projected_clock/all_results.json"),
    }
    for anchor, (path, result) in anchors.items():
        cache = path / "validation_raw/window_predictions.tsv"
        stats = json.loads(result.read_text())
        if (stats["dataset"], stats["fold"], stats["split"], stats["seed"]) != (
            "nips_task34", fold, "development", SEED
        ) or sha(cache) != (stats.get("predictions_sha256") or stats["raw_predictions_sha256"]):
            raise ValueError(f"Unexpected GRU cache identity: {path}")
        frame = pd.read_csv(cache, sep="\t", dtype={"questions": str, "concepts": str}).set_index(KEYS).sort_index()
        for col in ("questions", "concepts"):
            frame[col] = frame[col].map(canonical_ids)
        if not frame.index.equals(target.index) or any(
            not np.array_equal(frame[col], target[col]) for col in IDENTITY
        ):
            raise ValueError(f"QIKT semantic target mismatch: {path}")
        register(anchor, "qikt_mamba", "历史时钟双 GRU" if anchor == "history" else "步速外推双 GRU",
                 frame.late_mean, (cache,), stats, result)
        for partner in ("akt", "akt_v3"):
            blend = f"{anchor}_{partner}"
            register(blend, "qikt_akt_blend", f"{anchor} 75% 加 {partner} 25%",
                     .75 * scores[anchor] + .25 * scores[partner], ())
            refs = [anchor, partner]
            if partner == "akt_v3":
                refs.append(f"{anchor}_akt")
            for ref in refs:
                comparisons.append(dict(id=f"{blend}_vs_{ref}", baseline=ref, candidate=blend,
                                        evidence_kind="fixed_prediction_blend"))

    manifest = dict(title=f"Nips fold {fold} 开发 · AKTMoE 与作答前双 GRU 固定融合",
                    scope=dict(dataset="nips_task34", fold=fold, split="development",
                               evaluation_unit="question", context="QIKT 窗口 200 题，AKT 窗口 200 概念位置",
                               target_policy="exclude_first", target_keys=KEYS, min_targets=20, min_minority=5),
                    raw_sequences=str(raw_path), train_folds=[x for x in range(5) if x != fold],
                    eval_folds=[fold], trials=trials, sections=[dict(title="固定概率融合",
                        baseline="history", trials=list(scores), comparisons=comparisons)],
                    method_notes=["AKT 缓存以 float32 保存，目标题号和知识点由原始开发序列重建，已用检查点抽查。",
                                  "融合独立重算逐题 AUC。AKT 开发指标来自缓存复算，归档 all_results.json 属于正式划分。"])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (out / "cache_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw_path = ROOT / "data/nips_task34/train_valid_quelevel.csv"
    for fold in (0, 1):
        prepare_fold(args.archive.resolve(), raw_path, args.output_dir.resolve() / f"fold{fold}", fold)
