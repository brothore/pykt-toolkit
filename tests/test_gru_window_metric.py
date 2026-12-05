"""CPU tests for the QIKT dual-GRU window metric audit.

The fixtures are small synthetic validation tables.  No model, GPU, formal test
file, or training run is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1] / "scripts/qikt_switch"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_gru_window_metric as audit


def _raw_frame() -> pd.DataFrame:
    rows = [
        {
            "fold": 0,
            "uid": 10,
            "questions": "3,4,5,6,7",
            "concepts": "0,1,0_1,2,0",
            "responses": "1,0,1,0,1",
            "timestamps": "100,101,102,103,104",
        },
        {
            "fold": 0,
            "uid": 11,
            "questions": "8,9,10,11",
            "concepts": "1,2,1,2",
            "responses": "0,1,0,1",
            "timestamps": "200,201,202,203",
        },
        {
            "fold": 0,
            "uid": 12,
            "questions": "12,13,14",
            "concepts": "0_1,0,1",
            "responses": "1,1,0",
            "timestamps": "300,301,302",
        },
        # The native preprocessing requires at least three interactions.  This
        # row is deliberately outside the audited target population.
        {
            "fold": 0,
            "uid": 13,
            "questions": "15,16",
            "concepts": "1,2",
            "responses": "0,1",
            "timestamps": "400,401",
        },
    ]
    return pd.DataFrame(rows)


def _concept_ids(token: str) -> list[int]:
    return [] if token == "-1" else [int(value) for value in token.split("_")]


def _predictions(raw: pd.DataFrame) -> pd.DataFrame:
    scores = [0.10, 0.35, 0.62, 0.88, 0.21, 0.73, 0.44, 0.91, 0.05, 0.58, 0.67, 0.29]
    rows = []
    cursor = 0
    for row in raw.itertuples(index=False):
        questions = [int(value) for value in str(row.questions).split(",")]
        concepts = [str(value) for value in str(row.concepts).split(",")]
        responses = [int(value) for value in str(row.responses).split(",")]
        if len(questions) < 3:
            continue
        for qidx in range(1, len(questions)):
            kcs = _concept_ids(concepts[qidx])
            values = [str(questions[qidx])] * max(1, len(kcs))
            rows.append(
                {
                    "orirow": int(row.uid),
                    "qidx": qidx,
                    "late_trues": responses[qidx],
                    "late_mean": scores[cursor % len(scores)],
                    "questions": ",".join(values),
                    "concepts": ",".join(str(value) for value in reversed(kcs)),
                }
            )
            cursor += 1
    return pd.DataFrame(rows)


def _write_fixture(
    tmp_path: Path,
    raw: Optional[pd.DataFrame] = None,
    predictions: Optional[pd.DataFrame] = None,
) -> tuple[Path, Path]:
    raw = _raw_frame() if raw is None else raw
    predictions = _predictions(raw) if predictions is None else predictions
    raw_path = tmp_path / "train_valid_quelevel.csv"
    prediction_path = tmp_path / "window_predictions.tsv"
    raw.to_csv(raw_path, index=False)
    predictions.to_csv(prediction_path, sep="\t", index=False)
    return prediction_path, raw_path


def test_complete_synthetic_audit_writes_only_audit_json(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    output = tmp_path / "audit"
    report = audit.run_audit(
        prediction_path,
        raw_path,
        fold=0,
        output_dir=output,
        max_reference_sequences=2,
        check_native=False,
    )

    assert (output / "audit.json").is_file()
    assert not (output / "all_results.json").exists()
    assert report["split"] == "development"
    assert report["formal_test_evaluated"] is False
    assert report["gpu_used"] is False
    assert report["native_full_pipeline_verified"] is False
    assert report["windowauclate_mean"] is None
    assert report["audit_passed"] is True
    assert report["alignment"]["missing_keys"] == 0
    assert report["alignment"]["label_mismatches"] == 0
    assert report["alignment"]["question_mismatches"] == 0
    assert report["alignment"]["concept_mismatches"] == 0
    assert report["alignment"]["raw_short_sequences_excluded"] == 1

    predictions = pd.read_csv(prediction_path, sep="\t")
    labels = predictions["late_trues"].to_numpy(dtype=int)
    raw_scores = predictions["late_mean"].to_numpy(dtype=float)
    rounded = np.asarray([round(float(value), 4) for value in raw_scores])
    assert report["original_pooled_auc"] == pytest.approx(
        roc_auc_score(labels, raw_scores)
    )
    assert report["late_mean_reference_auc"] == pytest.approx(
        roc_auc_score(labels, rounded)
    )
    assert report["native_rounding_check"]["available"] is False
    assert report["native_reference"]["requested"] is False

    saved = json.loads((output / "audit.json").read_text())
    assert saved["native_full_pipeline_verified"] is False
    assert saved["windowauclate_mean"] is None


def test_rejects_label_mismatch_against_raw(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    predictions = pd.read_csv(prediction_path, sep="\t")
    predictions.loc[0, "late_trues"] = 1 - int(predictions.loc[0, "late_trues"])
    predictions.to_csv(prediction_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="label mismatch"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "out",
            check_native=False,
        )


def test_rejects_missing_and_duplicate_and_extra_qidx(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    original = pd.read_csv(prediction_path, sep="\t")

    missing = original[~((original["orirow"] == 10) & (original["qidx"] == 2))]
    missing.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="qidx coverage"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "missing",
            check_native=False,
        )

    duplicate = pd.concat([original, original.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="duplicate prediction keys"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "duplicate",
            check_native=False,
        )

    extra = original.copy()
    row = extra.iloc[[0]].copy()
    row["qidx"] = 6
    extra = pd.concat([extra, row], ignore_index=True)
    extra.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="qidx coverage"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "extra",
            check_native=False,
        )


def test_rejects_unknown_uid_and_first_question_target(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    original = pd.read_csv(prediction_path, sep="\t")

    unknown = original.copy()
    row = unknown.iloc[[0]].copy()
    row["orirow"] = 999
    unknown = pd.concat([unknown, row], ignore_index=True)
    unknown.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="uid coverage"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "unknown",
            check_native=False,
        )

    first = original.copy()
    first.loc[0, "qidx"] = 0
    first.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="qidx coverage"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "first",
            check_native=False,
        )


def test_rejects_question_and_concept_mismatch(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    original = pd.read_csv(prediction_path, sep="\t")

    wrong_question = original.copy()
    wrong_question.loc[0, "questions"] = "999"
    wrong_question.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="question mismatch"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "question",
            check_native=False,
        )

    wrong_concept = original.copy()
    wrong_concept.loc[0, "concepts"] = "999"
    wrong_concept.to_csv(prediction_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="concept mismatch"):
        audit.run_audit(
            prediction_path,
            raw_path,
            output_dir=tmp_path / "concept",
            check_native=False,
        )


def test_rounding_creates_cross_label_ties_and_changes_auc(tmp_path):
    raw = pd.DataFrame(
        [
            {
                "fold": 0,
                "uid": 20,
                "questions": "0,1,2,3,4",
                "concepts": "0,1,0,1,0",
                "responses": "0,0,1,0,1",
                "timestamps": "0,1,2,3,4",
            }
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "orirow": 20,
                "qidx": 1,
                "late_trues": 0,
                "late_mean": 0.50001,
                "questions": "1",
                "concepts": "1",
            },
            {
                "orirow": 20,
                "qidx": 2,
                "late_trues": 1,
                "late_mean": 0.50002,
                "questions": "2",
                "concepts": "0",
            },
            {
                "orirow": 20,
                "qidx": 3,
                "late_trues": 0,
                "late_mean": 0.2,
                "questions": "3",
                "concepts": "1",
            },
            {
                "orirow": 20,
                "qidx": 4,
                "late_trues": 1,
                "late_mean": 0.9,
                "questions": "4",
                "concepts": "0",
            },
        ]
    )
    prediction_path, raw_path = _write_fixture(tmp_path, raw=raw, predictions=predictions)
    report = audit.run_audit(
        prediction_path,
        raw_path,
        output_dir=tmp_path / "out",
        check_native=False,
    )

    effect = report["rounding_effect"]
    assert effect["groups_with_multiple_predictions"] == 0
    assert effect["created_cross_label_tie_pairs"] >= 1
    assert effect["mixed_label_tie_groups"] >= 1
    assert effect["rounding_changes_auc"] is True
    assert report["original_pooled_auc"] == pytest.approx(1.0)
    assert report["late_mean_reference_auc"] == pytest.approx(0.875)
    assert effect["raw"]["cross_label_tie_pairs"] == 0
    assert effect["rounded"]["cross_label_tie_pairs"] >= 1
    assert effect["mixed_label_tie_examples"][0]["rounded_score"] == pytest.approx(0.5)


def test_native_late_fusion_round_rule_matches_quick_round_for_singletons():
    scores = [
        0.00004,
        0.00005,
        0.12344,
        0.12345,
        0.49995,
        0.5,
        0.50005,
        0.99994,
        0.99995,
        1.0,
    ]
    result = audit._native_rounding_check(scores)
    if not result["available"]:
        pytest.skip(f"native pykt late_fusion unavailable: {result.get('error')}")
    assert result["all_equal_to_quick_round"] is True
    assert result["max_abs_error"] == 0.0
    assert result["actual_scores_sampled"] == len(scores)
    assert any(item["score"] == pytest.approx(0.12345) for item in result["examples"])
    for item in result["examples"]:
        assert item["actual"] == round(float(item["score"]), 4)


def test_native_preprocessing_matches_question_windows_on_representatives(tmp_path):
    prediction_path, raw_path = _write_fixture(tmp_path)
    report = audit.run_audit(
        prediction_path,
        raw_path,
        fold=0,
        output_dir=tmp_path / "native",
        max_reference_sequences=3,
        maxlen=4,
        check_native=True,
    )

    native = report["native_reference"]
    if not native["available"]:
        pytest.skip(f"native pykt preprocessing unavailable: {native.get('error')}")
    assert native["all_tensor_fields_equal"] is True
    assert native["coverage"]["full_population_verified"] is False
    assert native["windows_checked"] >= 4
    assert native["targets_checked"] >= 9
    assert native["native_dataset_missing_fields"] == ["qidxs", "rests", "orirow"]
    assert report["native_que_path_missing_field"]["probe"]["verified_by_runtime_probe"] is True
    assert report["native_full_pipeline_verified"] is False
    assert report["audit_passed"] is True
