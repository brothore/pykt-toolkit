"""Unit tests for the dependency-light GRU data-window generator.

These tests intentionally use only numpy/pandas/pytest.  The real
``KTQueDataset`` container check is left to the main agent; the emitted CSV is
nevertheless checked for the loader-relevant shape, padding, and
``selectmasks`` semantics here.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "qikt_switch"))
from gru_data_windows import PAD, build_windows  # noqa: E402


def _make_row(uid, fold, n, concepts=None, responses=None, timestamps=None, usetimes=None):
    questions = ",".join(str(1000 + i) for i in range(n))
    if concepts is None:
        concepts = ",".join("0_1" if i % 5 == 0 else ("1" if i % 2 else "0") for i in range(n))
    elif isinstance(concepts, (list, tuple)):
        concepts = ",".join(str(token) for token in concepts)
    if responses is None:
        responses = ",".join(str(i % 2) for i in range(n))
    elif isinstance(responses, (list, tuple)):
        responses = ",".join(str(int(value)) for value in responses)
    if timestamps is None:
        timestamps = ",".join(str(i * 10) for i in range(n))
    elif isinstance(timestamps, (list, tuple)):
        timestamps = ",".join(str(int(value)) for value in timestamps)
    row = {
        "uid": uid,
        "fold": fold,
        "questions": questions,
        "concepts": concepts,
        "responses": responses,
        "timestamps": timestamps,
    }
    if usetimes is not None:
        if isinstance(usetimes, (list, tuple)):
            usetimes = ",".join(str(int(value)) for value in usetimes)
        row["usetimes"] = usetimes
    return row


def _native_targets(n, chunk=200, min_tail=3):
    """Independent copy of the project's native chunk/target rule."""
    targets = []
    offset = 0
    while n - offset >= chunk:
        targets.extend(range(offset + 1, offset + chunk))
        offset += chunk
    tail = n - offset
    if tail >= min_tail:
        targets.extend(range(offset + 1, n))
    return set(targets)


def _int_list(value):
    return [int(token) for token in str(value).split(",")]


def _target_pairs(audit):
    return {(item["uid"], item["source_qidx"]) for item in audit["target_mapping"]}


def _check_padded_shape(frame, length):
    for _, row in frame.iterrows():
        source = _int_list(row["source_qidx"])
        mask = _int_list(row["selectmasks"])
        assert len(source) == length
        assert len(mask) == length
        assert set(mask).issubset({1, PAD})
        size = sum(value != PAD for value in source)
        assert all(value == PAD for value in source[size:])
        assert all(value == PAD for value in mask[size:])
        columns = ["questions", "concepts", "responses", "timestamps", "selectmasks", "source_qidx"]
        if "usetimes" in frame.columns:
            columns.append("usetimes")
        for column in columns:
            assert len(str(row[column]).split(",")) == length


def test_folds_are_isolated_and_fold0_is_rejected():
    raw = pd.DataFrame(
        [
            _make_row(1, 1, 250),
            _make_row(2, 2, 3),
            _make_row(99, 0, 250),
        ]
    )
    windows, audit = build_windows(raw, [1, 2], "boundary", length=200, history=32)
    assert set(windows["fold"].tolist()) == {1, 2}
    assert 99 not in set(windows["uid"].tolist())
    assert audit["invariants"]["fold0_used"] is False
    assert audit["invariants"]["only_requested_folds"] is True
    assert audit["input_rows"] == 2
    with pytest.raises(ValueError, match="fold 0"):
        build_windows(raw, [0, 1], "boundary", length=200, history=32)


def test_boundary_targets_equal_native_and_masks_are_causal():
    raw = pd.DataFrame(
        [
            _make_row(10, 1, 250),
            _make_row(11, 1, 203),
            _make_row(12, 1, 202),
            _make_row(13, 1, 3),
            _make_row(14, 1, 2),
        ]
    )
    windows, audit = build_windows(raw, [1], "boundary", length=200, history=32)
    expected_by_uid = {
        int(row.uid): _native_targets(int(len(row.questions.split(","))))
        for row in raw.itertuples()
    }
    for uid, expected in expected_by_uid.items():
        got = {item["source_qidx"] for item in audit["target_mapping"] if item["uid"] == uid}
        assert got == expected
    counts = Counter((item["uid"], item["source_qidx"]) for item in audit["target_mapping"])
    assert all(count == 1 for count in counts.values())
    assert audit["duplication_count"] == 0
    assert audit["target_coverage"]["native_coverage_ratio"] == 1.0
    assert audit["invariants"]["native_target_set_equal"] is True
    assert audit["invariants"]["all_fields_length_equal_length"] is True
    assert audit["invariants"]["labels_copied_from_raw"] is True
    assert audit["invariants"]["selectmask_one_count_equals_selected_targets"] is True
    json.dumps(audit, allow_nan=False)

    assert all(window["target_count"] <= 32 for window in audit["windows"])
    assert all(window["target_count"] <= 199 for window in audit["windows"])
    assert all(window["context_count"] >= 1 for window in audit["windows"])
    _check_padded_shape(windows, 200)
    for _, row in windows.iterrows():
        source = _int_list(row["source_qidx"])
        mask = np.asarray(_int_list(row["selectmasks"]))
        local_targets = np.flatnonzero(mask == 1)
        assert all(position >= 1 for position in local_targets)
        assert all(source[int(position)] != PAD for position in local_targets)
        assert all(source[int(position)] > 0 for position in local_targets)
        size = sum(value != PAD for value in source)
        assert len(local_targets) > 0
        assert np.all(mask[size:] == PAD)

    for item in audit["target_mapping"]:
        window = audit["windows"][item["window"]]
        source = _int_list(windows.iloc[item["window"]]["source_qidx"])
        assert source[item["local_position"]] == item["source_qidx"]
        assert item["local_position"] >= 1
        assert item["source_qidx"] > 0
        assert all(qidx < item["source_qidx"] for qidx in window["context_qidx"])


def test_boundary_includes_tail_only_when_native_rule_would_score_it():
    raw = pd.DataFrame(
        [
            _make_row(20, 1, 202),
            _make_row(21, 1, 203),
        ]
    )
    _, audit = build_windows(raw, [1], "boundary", length=200, history=64)
    got20 = {item["source_qidx"] for item in audit["target_mapping"] if item["uid"] == 20}
    got21 = {item["source_qidx"] for item in audit["target_mapping"] if item["uid"] == 21}
    assert got20 == set(range(1, 200))
    assert 200 not in got20 and 201 not in got20
    assert got21 == set(range(1, 200)) | {201, 202}
    assert 200 not in got21
    assert audit["dropped_native_tail_events"] == 2
    assert audit["dropped_native_tail_sequences"] == 1


def test_multiscale_targets_are_identical_across_history_views():
    raw = pd.DataFrame(
        [
            _make_row(30, 1, 250),
            _make_row(31, 1, 3),
        ]
    )
    windows20, audit20 = build_windows(
        raw, [1], "multiscale", length=200, history=20, seed=42
    )
    windows50, audit50 = build_windows(
        raw, [1], "multiscale", length=200, history=50, seed=42
    )
    windows199, audit199 = build_windows(
        raw, [1], "multiscale", length=200, history=199, seed=42
    )
    assert _target_pairs(audit20) == _target_pairs(audit50) == _target_pairs(audit199)
    assert windows199["fold"].nunique() == 1
    assert audit20["selected_target_count"] == audit50["selected_target_count"]
    assert audit20["unique_targets"] == audit50["unique_targets"]
    assert audit20["selection"]["target_set_independent_of_history"] is True
    assert not audit20["uids_without_selected_targets"]
    assert audit20["uids_with_real_targets_without_selection"] == []
    assert all(item["source_qidx"] > 0 for item in audit20["target_mapping"])

    for windows, audit, history in (
        (windows20, audit20, 20),
        (windows50, audit50, 50),
    ):
        _check_padded_shape(windows, 200)
        for _, row in windows.iterrows():
            source = _int_list(row["source_qidx"])
            mask = np.asarray(_int_list(row["selectmasks"]))
            size = sum(value != PAD for value in source)
            local_targets = np.flatnonzero(mask == 1)
            assert local_targets.tolist() == [size - 1]
            target = source[size - 1]
            assert target > 0
            assert size - 1 <= history
            assert all(qidx < target for qidx in source[: size - 1])


def test_related_keeps_real_order_labels_and_kc_filter_or_recent_fallback():
    concepts30 = ["0"] * 5 + ["99_98"] + ["0"] * 5
    concepts31 = ["0", "1", "0", "1", "0", "0", "1_2", "1", "0", "1", "0"]
    raw = pd.DataFrame(
        [
            _make_row(30, 1, 11, concepts=concepts30),
            _make_row(31, 1, 11, concepts=concepts31),
        ]
    )
    windows, audit = build_windows(raw, [1], "related", length=200, history=4, seed=42)
    _, multiscale_audit = build_windows(
        raw, [1], "multiscale", length=200, history=4, seed=42
    )
    assert _target_pairs(audit) == _target_pairs(multiscale_audit)

    raw_by_uid = {
        int(row.uid): {
            "questions": _int_list(row.questions),
            "concepts": str(row.concepts).split(","),
            "responses": _int_list(row.responses),
            "timestamps": _int_list(row.timestamps),
        }
        for row in raw.itertuples()
    }

    for _, row in windows.iterrows():
        uid = int(row["uid"])
        source = _int_list(row["source_qidx"])
        source_tokens = [token for token in str(row["source_qidx"]).split(",")]
        size = sum(value != PAD for value in source)
        mask = _int_list(row["selectmasks"])
        local_targets = np.flatnonzero(np.asarray(mask) == 1).tolist()
        assert local_targets == [size - 1]
        target = source[size - 1]
        context = source[: size - 1]
        assert context == sorted(context)
        assert all(qidx < target for qidx in context)
        assert context[-1] == target - 1
        assert len(context) <= 4
        assert source_tokens[size:] == [str(PAD)] * (200 - size)

        raw_questions = raw_by_uid[uid]["questions"]
        raw_concepts = raw_by_uid[uid]["concepts"]
        raw_responses = raw_by_uid[uid]["responses"]
        raw_timestamps = raw_by_uid[uid]["timestamps"]
        got_questions = _int_list(row["questions"])
        got_concepts = str(row["concepts"]).split(",")
        got_responses = _int_list(row["responses"])
        got_timestamps = _int_list(row["timestamps"])
        for position, qidx in enumerate(source[:size]):
            assert got_questions[position] == raw_questions[qidx]
            assert got_concepts[position] == raw_concepts[qidx]
            assert got_responses[position] == raw_responses[qidx]
            assert got_timestamps[position] == raw_timestamps[qidx]

    target5 = [
        window
        for window in audit["windows"]
        if window["uid"] == 30 and window["target_qidx"] == [5]
    ]
    assert len(target5) == 1
    assert target5[0]["context_qidx"] == [1, 2, 3, 4]
    assert target5[0]["related_context_rule"] == "recent_fallback"

    target6 = [
        window
        for window in audit["windows"]
        if window["uid"] == 31 and window["target_qidx"] == [6]
    ]
    assert len(target6) == 1
    assert target6[0]["context_qidx"] == [1, 3, 5]
    assert target6[0]["related_context_rule"] == "kc_related"


def test_seed_reproduces_views_and_changes_target_sample():
    raw = pd.DataFrame(
        [
            _make_row(40, 1, 250),
            _make_row(41, 1, 250),
        ]
    )
    windows_a, audit_a = build_windows(
        raw, [1], "multiscale", length=200, history=50, seed=42
    )
    windows_b, audit_b = build_windows(
        raw, [1], "multiscale", length=200, history=50, seed=42
    )
    assert windows_a.equals(windows_b)
    assert audit_a == audit_b

    _, audit_c = build_windows(
        raw, [1], "multiscale", length=200, history=50, seed=7
    )
    assert _target_pairs(audit_a) != _target_pairs(audit_c)


def test_padding_multikc_and_optional_usetimes_are_preserved():
    raw = pd.DataFrame(
        [
            _make_row(
                50,
                1,
                250,
                concepts=[("0_1" if i % 4 == 0 else ("2" if i % 2 else "1")) for i in range(250)],
                usetimes=[i + 1 for i in range(250)],
            )
        ]
    )
    windows, audit = build_windows(raw, [1], "boundary", length=200, history=64)
    assert "usetimes" in windows.columns
    _check_padded_shape(windows, 200)
    raw_concepts = str(raw.iloc[0]["concepts"]).split(",")
    raw_usetimes = _int_list(raw.iloc[0]["usetimes"])
    saw_multikc = False
    for _, row in windows.iterrows():
        source = _int_list(row["source_qidx"])
        concepts = str(row["concepts"]).split(",")
        usetimes = _int_list(row["usetimes"])
        for position, qidx in enumerate(source):
            if qidx == PAD:
                assert concepts[position] == str(PAD)
                assert usetimes[position] == PAD
                continue
            assert concepts[position] == raw_concepts[qidx]
            assert usetimes[position] == raw_usetimes[qidx]
            saw_multikc = saw_multikc or "_" in concepts[position]
    assert saw_multikc
    assert audit["invariants"]["padding_only_after_real_source"] is True
    assert audit["invariants"]["selectmask_values_only_1_or_minus1"] is True


def test_unsupported_mode_and_invalid_history_fail_loudly():
    raw = pd.DataFrame([_make_row(60, 1, 20)])
    with pytest.raises(ValueError, match="unsupported mode"):
        build_windows(raw, [1], "progressive_related", length=200, history=20)
    with pytest.raises(ValueError, match="history"):
        build_windows(raw, [1], "multiscale", length=200, history=200)
    windows, audit = build_windows(raw, [1], "multiscale", length=5, history=199)
    assert audit["history_requested"] == 199
    assert audit["history"] == 4
    assert audit["history_capped"] is True
    _check_padded_shape(windows, 5)
