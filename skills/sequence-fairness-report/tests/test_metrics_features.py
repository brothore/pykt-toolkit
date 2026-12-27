"""Behavioural tests for the reusable fairness metrics and sequence features."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fairness_report.features import build_features, group_masks
from fairness_report.metrics import compare_sequences, overall, sequence_table


def event_frame(uid, labels, scores=None):
    labels = np.asarray(labels, dtype=int)
    if scores is None:
        scores = np.linspace(0.01, 0.99, len(labels))
    return pd.DataFrame(
        {
            "orirow": [str(uid)] * len(labels),
            "qidx": np.arange(1, len(labels) + 1),
            "late_trues": labels,
            "late_mean": np.asarray(scores, dtype=float),
        }
    )


def sequence_frame(aucs, uids=None, n=100, minority=30):
    if uids is None:
        uids = [str(i) for i in range(len(aucs))]
    return pd.DataFrame(
        {"n": [n] * len(aucs), "minority": [minority] * len(aucs), "auc": np.asarray(aucs, dtype=float)},
        index=pd.Index([str(uid) for uid in uids], name="orirow"),
    )


def make_raw(rows):
    records = []
    for row in rows:
        concepts = [kc if isinstance(kc, (list, tuple)) else [kc] for kc in row["concepts"]]
        timestamps = row["timestamps"]
        records.append(
            {
                "uid": row["uid"],
                "fold": row["fold"],
                "questions": ",".join(map(str, row["questions"])),
                "concepts": ",".join("_".join(map(str, kcs)) for kcs in concepts),
                "responses": ",".join(map(str, row["responses"])),
                "timestamps": "" if timestamps is None else ",".join(map(str, timestamps)),
            }
        )
    return pd.DataFrame(records)


def test_sequence_table_keeps_all_sequences_and_excludes_single_class_from_macro():
    frame = pd.concat(
        [
            event_frame(
                "1",
                [0] * 5 + [1] * 20,
                np.r_[np.linspace(0.05, 0.45, 5), np.linspace(0.55, 0.95, 20)],
            ),
            event_frame("2", [1] * 20, np.linspace(0.05, 0.95, 20)),
            event_frame(
                "3",
                [0] * 10 + [1] * 15,
                np.r_[np.linspace(0.05, 0.45, 10), np.linspace(0.55, 0.95, 15)],
            ),
            event_frame(
                "4",
                [0] * 15 + [1] * 10,
                np.r_[np.linspace(0.55, 0.95, 15), np.linspace(0.05, 0.45, 10)],
            ),
        ],
        ignore_index=True,
    )
    table = sequence_table(frame)
    assert set(table.index) == {"1", "2", "3", "4"}
    assert np.isnan(table.loc["2", "auc"])
    assert table.loc["1", "auc"] == pytest.approx(1.0)
    assert table.loc["4", "auc"] == pytest.approx(0.0)

    result = overall(frame)
    assert result["total_sequences"] == 4
    assert result["two_class_sequences"] == 3
    assert result["single_class_sequences"] == 1
    assert result["primary_n"] == 3
    assert result["macro_auc"] == pytest.approx((1.0 + 1.0 + 0.0) / 3.0)
    assert result["min_orirows"] == ["4"]
    assert result["max_orirows"] == ["1", "3"]


def test_variance_identity_is_reconstructed_without_error():
    rng = np.random.default_rng(7)
    baseline = np.clip(0.55 + rng.normal(0, 0.12, 40), 0.01, 0.99)
    delta = rng.normal(0.01, 0.04, 40)
    base = sequence_frame(baseline)
    candidate = sequence_frame(np.clip(baseline + delta, 0.0, 1.0))
    result = compare_sequences(base, candidate, bootstrap=0)
    variance = result["variance"]
    assert result["ci95"] == {}
    assert variance["reconstruction_error"] == pytest.approx(0.0, abs=1e-12)
    assert variance["variance_delta"] == pytest.approx(
        variance["gain_variance"] + variance["covariance_twice"], abs=1e-12
    )


def test_uniform_equal_gain_leaves_std_unchanged():
    values = np.array([0.25, 0.375, 0.5, 0.625, 0.75, 0.25, 0.375, 0.5, 0.625, 0.75])
    base = sequence_frame(values)
    candidate = sequence_frame(values + 0.125)
    result = compare_sequences(base, candidate, bootstrap=0)
    assert result["deltas"]["std_ddof0"] == pytest.approx(0.0, abs=1e-15)
    assert result["deltas"]["range"] == pytest.approx(0.0, abs=1e-15)
    assert result["deltas"]["macro_auc"] == pytest.approx(0.125)
    assert result["checks"]["std_reduced"] is False
    assert result["checks"]["range_reduced"] is False
    assert result["group_diagnostics"]["strong_preserved"] is True
    assert result["point_pass_without_pooled"] is False
    assert result["strict_no_decline"] is True
    assert result["improved"] == 10
    assert result["worsened"] == 0


def test_strong_decline_is_diagnostic_for_all_students_and_gate_for_legacy():
    baseline = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 0.95])
    candidate = np.array([0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92])
    result = compare_sequences(sequence_frame(baseline), sequence_frame(candidate), bootstrap=0)
    assert result["deltas"]["std_ddof0"] < 0
    assert result["deltas"]["range"] < 0
    assert result["group_diagnostics"]["strong_preserved"] is False
    assert result["point_pass_without_pooled"] is True
    legacy = compare_sequences(sequence_frame(baseline), sequence_frame(candidate), 20, 5, bootstrap=0)
    assert legacy["point_pass_without_pooled"] is False
    assert result["strict_no_decline"] is False
    assert result["worsened"] > 0


def test_compare_rejects_missing_uid_instead_of_inner_joining():
    base = sequence_frame([0.5, 0.6, 0.7, 0.8, 0.9], uids=["1", "2", "3", "4", "5"])
    candidate = base.iloc[:4].copy()
    with pytest.raises(ValueError, match="aligned|missing|extra"):
        compare_sequences(base, candidate, bootstrap=0)

    same_length = base.copy()
    same_length.index = ["1", "2", "3", "4", "9"]
    with pytest.raises(ValueError, match="aligned|missing|extra"):
        compare_sequences(base, same_length, bootstrap=0)


def test_compare_rejects_n_or_minority_mismatch():
    base = sequence_frame([0.5, 0.6, 0.7, 0.8])
    candidate = base.copy()
    candidate.loc["1", "n"] = 101
    with pytest.raises(ValueError, match="n/minority"):
        compare_sequences(base, candidate, bootstrap=0)


def test_training_thresholds_do_not_change_when_eval_data_change():
    train_rows = [
        {
            "uid": i + 1,
            "fold": 0,
            "questions": [1, 2, 3],
            "concepts": [[1], [1], [2]],
            "responses": [i % 2, 1, 0],
            "timestamps": [0, 60000 + i * 1000, 180000 + i * 2000],
        }
        for i in range(6)
    ]
    eval_rows = [
        {
            "uid": 100,
            "fold": 1,
            "questions": [1, 2],
            "concepts": [[1], [1, 2]],
            "responses": [1, 0],
            "timestamps": [0, 60000],
        },
        {
            "uid": 101,
            "fold": 1,
            "questions": [2, 3],
            "concepts": [[2, 3], [3]],
            "responses": [0, 1],
            "timestamps": [0, 120000],
        },
    ]
    raw = make_raw(train_rows + eval_rows)
    features_before, thresholds_before = build_features(raw, [0], [1])
    assert list(features_before.index) == ["100", "101"]

    modified = raw.copy()
    eval_mask = modified["fold"] == 1
    modified.loc[eval_mask, "questions"] = "9,8,7"
    modified.loc[eval_mask, "concepts"] = "9_8,8,7"
    modified.loc[eval_mask, "responses"] = "0,1,0"
    modified.loc[eval_mask, "timestamps"] = "0,999999,1999999"
    features_after, thresholds_after = build_features(modified, [0], [1])

    assert thresholds_before == thresholds_after
    assert features_before["question_targets"].tolist() != features_after["question_targets"].tolist()


def test_multi_kc_prefix_support_is_strictly_causal():
    train_rows = [
        {
            "uid": uid,
            "fold": 0,
            "questions": [1, 2, 3, 4],
            "concepts": [[1], [2], [3], [4]],
            "responses": [1, 0, 1, 0],
            "timestamps": [0, 1, 2, 3],
        }
        for uid in [1, 2]
    ]
    eval_rows = [
        {
            "uid": 10,
            "fold": 1,
            "questions": [1, 2, 3],
            "concepts": [[1, 2], [1, 3], [2, 4]],
            "responses": [1, 0, 1],
            "timestamps": [0, 60000, 120000],
        },
        {
            "uid": 11,
            "fold": 1,
            "questions": [1, 2],
            "concepts": [[1, 2], [1, 1]],
            "responses": [1, 1],
            "timestamps": [0, 1000],
        },
    ]
    features, _ = build_features(make_raw(train_rows + eval_rows), [0], [1])
    # UID 10: target supports are (1+0)/2 and (1+0)/2; the current question is
    # not added before its own lookup.
    assert features.loc["10", "mean_prefix_kc_support"] == pytest.approx(0.5)
    # UID 11: both copies of KC 1 see the same pre-target count of one.  A
    # sequential update would make the second copy see two.
    assert features.loc["11", "mean_prefix_kc_support"] == pytest.approx(1.0)


def test_unseen_question_is_counted_as_low_frequency():
    train_rows = [
        {
            "uid": uid,
            "fold": 0,
            "questions": [1, 1],
            "concepts": [[1], [1]],
            "responses": [1, 0],
            "timestamps": [0, 1000],
        }
        for uid in [1, 2, 3, 4, 5]
    ]
    train_rows.append(
        {
            "uid": 6,
            "fold": 0,
            "questions": [2, 2],
            "concepts": [[2], [2]],
            "responses": [0, 1],
            "timestamps": [0, 1000],
        }
    )
    eval_row = {
        "uid": 20,
        "fold": 1,
        "questions": [1, 1, 999],
        "concepts": [[1], [1], [2]],
        "responses": [1, 0, 1],
        "timestamps": [0, 1000, 2000],
    }
    features, thresholds = build_features(make_raw(train_rows + [eval_row]), [0], [1])
    assert thresholds["rare_cutoff"] == pytest.approx(4.0)
    assert features.loc["20", "rare_question_fraction"] == pytest.approx(0.5)


def test_missing_timestamps_are_not_imputed_and_are_reported():
    train_rows = [
        {
            "uid": uid,
            "fold": 0,
            "questions": [1, 2],
            "concepts": [[1], [2]],
            "responses": [1, 0],
            "timestamps": [0, 1000],
        }
        for uid in [1, 2, 3]
    ]
    eval_row = {
        "uid": 30,
        "fold": 1,
        "questions": [1, 2],
        "concepts": [[1], [2]],
        "responses": [1, 0],
        "timestamps": None,
    }
    features, thresholds = build_features(make_raw(train_rows + [eval_row]), [0], [1])
    assert np.isnan(features.loc["30", "mean_log_gap"])
    assert np.isnan(features.loc["30", "large_gap_fraction"])
    assert not bool(features.loc["30", "timestamps_available"])
    assert thresholds["train_timestamp_available"] == 3
    assert thresholds["train_timestamp_missing"] == 0


def test_group_masks_use_fixed_baseline_tails_and_leave_missing_features_false():
    index = pd.Index([str(i) for i in range(10)], name="orirow")
    paired = pd.DataFrame(
        {
            "baseline_auc": np.linspace(0.1, 1.0, 10),
            "candidate_auc": np.linspace(0.1, 1.0, 10),
            "delta": np.zeros(10),
            "question_targets": np.full(10, 200),
            "correctness_posthoc": np.full(10, 0.7),
            "switch_rate_posthoc": np.full(10, 0.2),
            "rare_question_fraction": np.full(10, 0.1),
            "distinct_kcs": np.full(10, 4),
            "mean_prefix_kc_support": np.full(10, 2.0),
            "mean_log_gap": np.arange(10, dtype=float),
            "large_gap_fraction": np.full(10, 0.1),
            "multikc_fraction": np.full(10, 0.2),
        },
        index=index,
    )
    paired.loc["3", "mean_log_gap"] = np.nan
    thresholds = {
        "rare_question_fraction": 0.5,
        "mean_log_gap": 0.5,
        "large_gap_fraction": 0.5,
        "mean_prefix_kc_support": 0.5,
        "distinct_kcs": 0.5,
        "multikc_fraction": 0.5,
    }
    masks = group_masks(paired, thresholds)
    assert len(masks) == 15
    assert masks["fixed_baseline_weak10"].sum() == 1
    assert masks["fixed_baseline_weak20"].sum() == 2
    assert masks["fixed_baseline_weak25"].sum() == 3
    assert masks["fixed_baseline_strong25"].sum() == 3
    assert bool(masks["all"].all())
    assert not bool(masks["mean_log_gap_ge_train_q75"].loc["3"])


def test_short_and_one_minority_students_included_once():
    frame = pd.concat([event_frame(1, [1, 0]), event_frame(2, [0, 1]),
                       event_frame(3, [0] * 200 + [1], [.5] * 201),
                       event_frame(4, [1, 1])], ignore_index=True)
    stats = overall(frame)
    assert stats["primary_n"] == 3
    assert stats["events"] == 207
    assert stats["single_class_events"] == 2
    assert stats["macro_auc"] == pytest.approx(.5)
    assert stats["std_ddof0"] == pytest.approx(np.std([0, 1, .5]))
