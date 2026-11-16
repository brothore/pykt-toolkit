"""CPU-only unit tests for the statistical student simulator.

The tests use small synthetic que-level frames.  They do not import torch/pykt,
do not touch a GPU, and do not read the real dataset.  The real full199
container check and the real-data run are left to the main agent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "qikt_switch"))
from gru_student_simulator import PAD, simulate_training_views  # noqa: E402

LENGTH = 200
TRAINING_FOLDS = (1, 2, 3, 4)


def _ints(value):
    return [int(token) for token in str(value).split(",")]


def _make_raw_row(uid, fold, n=9, offset=0, with_usetimes=False):
    questions = [1000 + offset * 100 + index for index in range(n)]
    concepts = [
        "0_1" if index % 3 == 0 else str((index + offset) % 4)
        for index in range(n)
    ]
    responses = [1 if (index + offset) % 3 != 0 else 0 for index in range(n)]
    timestamps = [1600000000 + offset * 1000 + index * 10 for index in range(n)]
    row = {
        "uid": int(uid),
        "fold": int(fold),
        "questions": ",".join(str(value) for value in questions),
        "concepts": ",".join(concepts),
        "responses": ",".join(str(value) for value in responses),
        "timestamps": ",".join(str(value) for value in timestamps),
    }
    if with_usetimes:
        row["usetimes"] = ",".join(str(100 + index) for index in range(n))
    return row


def _make_raw(with_usetimes=False):
    fold0_row = _make_raw_row(9, 0, offset=0, with_usetimes=with_usetimes)
    # Deliberately different from the training distribution.  If fold0 leaked
    # into fitting, the global rate and generated responses would change.
    fold0_row["responses"] = ",".join(["0"] * 9)
    rows = [
        fold0_row,
        _make_raw_row(101, 1, offset=1, with_usetimes=with_usetimes),
        _make_raw_row(102, 2, offset=2, with_usetimes=with_usetimes),
        _make_raw_row(103, 3, offset=3, with_usetimes=with_usetimes),
        _make_raw_row(104, 4, offset=4, with_usetimes=with_usetimes),
    ]
    return pd.DataFrame(rows)


def _raw_records(raw):
    records = {}
    for row in raw.to_dict("records"):
        uid = int(row["uid"])
        records[uid] = {
            "fold": int(row["fold"]),
            "questions": _ints(row["questions"]),
            "concepts": str(row["concepts"]).split(","),
            "responses": _ints(row["responses"]),
            "timestamps": _ints(row["timestamps"]),
            "usetimes": _ints(row["usetimes"]) if "usetimes" in row else None,
        }
    return records


def _pack(values):
    values = list(values)
    padding = LENGTH - len(values)
    if padding < 0:
        raise ValueError("row is longer than LENGTH")
    return ",".join(str(value) for value in values + [PAD] * padding)


def _template_row_from_positions(
    records, uid, positions, target_position, with_usetimes=False
):
    positions = [int(position) for position in positions]
    target_position = int(target_position)
    if not (0 <= target_position < len(positions)):
        raise ValueError("target position is outside the real positions")
    record = records[int(uid)]
    selectmasks = [PAD] * LENGTH
    selectmasks[target_position] = 1
    row = {
        "fold": int(record["fold"]),
        "uid": int(uid),
        "questions": _pack(record["questions"][position] for position in positions),
        "concepts": _pack(record["concepts"][position] for position in positions),
        "responses": _pack(record["responses"][position] for position in positions),
        "timestamps": _pack(record["timestamps"][position] for position in positions),
        "selectmasks": ",".join(str(value) for value in selectmasks),
        "source_qidx": _pack(positions),
    }
    if with_usetimes:
        row["usetimes"] = _pack(record["usetimes"][position] for position in positions)
    return row


def _template_row(records, uid, context, target, with_usetimes=False):
    return _template_row_from_positions(
        records,
        uid,
        list(context) + [int(target)],
        len(context),
        with_usetimes=with_usetimes,
    )


def _make_template(raw, with_usetimes=False):
    records = _raw_records(raw)
    rows = [
        _template_row(records, 101, [0, 1, 2], 3, with_usetimes=with_usetimes),
        _template_row(records, 101, [2, 3, 4], 5, with_usetimes=with_usetimes),
        _template_row(records, 102, [0, 1, 2], 3, with_usetimes=with_usetimes),
        # Non-weak row: still validated, never emitted.
        _template_row(records, 103, [0, 1], 2, with_usetimes=with_usetimes),
    ]
    return pd.DataFrame(rows)


def _replace_tokens(text, replacements):
    tokens = str(text).split(",")
    for position, value in replacements.items():
        tokens[int(position)] = str(value)
    return ",".join(tokens)


def _weak_template_rows(template, weak_uids):
    return template[template["uid"].isin(list(weak_uids))].reset_index(drop=True)


def test_fold0_mutation_does_not_change_fit_or_generation():
    raw = _make_raw()
    template = _make_template(raw)
    weak = [101, 102]

    frame_before, audit_before = simulate_training_views(raw, template, weak, seed=13)

    mutated = raw.copy()
    fold0_mask = mutated["fold"] == 0
    mutated.loc[fold0_mask, "questions"] = ",".join(
        str(5000 + index) for index in range(9)
    )
    mutated.loc[fold0_mask, "concepts"] = ",".join(["9"] * 9)
    mutated.loc[fold0_mask, "responses"] = ",".join(["1"] * 9)
    mutated.loc[fold0_mask, "timestamps"] = ",".join(str(value) for value in range(9))

    frame_after, audit_after = simulate_training_views(mutated, template, weak, seed=13)

    pd.testing.assert_frame_equal(frame_before, frame_after)
    assert audit_before == audit_after
    assert audit_before["fold0_used"] is False
    assert audit_before["labels_are_synthetic"] is True
    assert audit_before["raw_input_rows"] == len(raw)
    assert audit_before["training_uid_count"] == 4
    assert audit_before["parameters"]["global_training_accuracy"] == pytest.approx(
        24.0 / 36.0
    )


def test_seed_reproducibility_probability_bounds_and_json():
    raw = _make_raw()
    template = _make_template(raw)
    weak = [101, 102]

    frame_a, audit_a = simulate_training_views(raw, template, weak, seed=42)
    frame_b, audit_b = simulate_training_views(raw, template, weak, seed=42)
    assert frame_a.equals(frame_b)
    assert audit_a == audit_b
    json.dumps(audit_a, allow_nan=False)

    probabilities = [
        row["predicted_target_probability"] for row in audit_a["rows"]
    ]
    assert probabilities
    assert all(0.05 <= probability <= 0.95 for probability in probabilities)

    frame_c, audit_c = simulate_training_views(raw, template, weak, seed=7)
    assert frame_a["responses"].tolist() != frame_c["responses"].tolist()
    assert audit_a["parameters"]["seed"] == 42
    assert audit_c["parameters"]["seed"] == 7


def test_padding_masks_history_and_real_fields_are_preserved():
    raw = _make_raw()
    template = _make_template(raw)
    weak = [101, 102]

    frame, audit = simulate_training_views(raw, template, weak, seed=42)
    expected = _weak_template_rows(template, weak)
    assert len(frame) == len(expected) == 3
    assert audit["synthetic_rows"] == 3
    assert audit["selected_target_count"] == 3
    assert audit["real_valid_responses"] == sum(
        sum(value != PAD for value in _ints(row["source_qidx"])) for _, row in expected.iterrows()
    )

    changed_response_rows = 0
    for (_, output), (_, source) in zip(frame.iterrows(), expected.iterrows()):
        for column in ["questions", "concepts", "timestamps", "selectmasks", "source_qidx"]:
            assert output[column] == source[column]
        assert output["fold"] == source["fold"]
        assert output["uid"] != source["uid"]
        assert output["source_uid"] == source["uid"]
        assert output["is_synthetic"] == 1
        if output["responses"] != source["responses"]:
            changed_response_rows += 1

        source_qidx = _ints(source["source_qidx"])
        mask = _ints(source["selectmasks"])
        response_tokens = _ints(output["responses"])
        n_real = sum(value != PAD for value in source_qidx)
        target_positions = np.flatnonzero(np.asarray(mask) == 1).tolist()

        assert len(source_qidx) == len(mask) == len(response_tokens) == LENGTH
        assert set(mask).issubset({1, PAD})
        assert len(target_positions) == 1
        target_position = target_positions[0]
        assert target_position == n_real - 1
        assert target_position >= 1
        assert source_qidx[:n_real] == sorted(source_qidx[:n_real])
        assert all(
            source_qidx[position] < source_qidx[position + 1]
            for position in range(n_real - 1)
        )
        assert source_qidx[target_position] > 0

        assert all(value == PAD for value in source_qidx[n_real:])
        assert all(value == PAD for value in mask[n_real:])
        assert all(value == PAD for value in response_tokens[n_real:])
        assert all(value in (0, 1) for value in response_tokens[:n_real])
        for column in [
            "questions",
            "concepts",
            "responses",
            "timestamps",
            "selectmasks",
            "source_qidx",
        ]:
            assert len(str(output[column]).split(",")) == LENGTH

        raw_row = raw.loc[raw["uid"] == int(source["uid"])].iloc[0]
        raw_questions = _ints(raw_row["questions"])
        raw_concepts = str(raw_row["concepts"]).split(",")
        raw_timestamps = _ints(raw_row["timestamps"])
        output_questions = _ints(output["questions"])
        output_concepts = str(output["concepts"]).split(",")
        output_timestamps = _ints(output["timestamps"])
        for position, qidx in enumerate(source_qidx[:n_real]):
            assert output_questions[position] == raw_questions[qidx]
            assert output_concepts[position] == raw_concepts[qidx]
            assert output_timestamps[position] == raw_timestamps[qidx]

    assert changed_response_rows > 0
    assert audit["invariants"]["responses_regenerated"] is True
    assert audit["invariants"]["padding_preserved"] is True


def test_synthetic_uids_are_sequential_disjoint_and_source_preserved():
    raw = _make_raw()
    template = _make_template(raw)
    weak = [101, 102]

    frame, audit = simulate_training_views(raw, template, weak, seed=42)
    training_uids = set(
        int(uid) for uid in raw.loc[raw["fold"].isin(TRAINING_FOLDS), "uid"].tolist()
    )
    start = max(training_uids) + 1

    assert frame["uid"].tolist() == [start + index for index in range(len(frame))]
    assert set(frame["uid"]).isdisjoint(set(int(uid) for uid in raw["uid"].tolist()))
    assert set(frame["uid"]).isdisjoint(training_uids)
    assert frame["source_uid"].tolist() == [101, 101, 102]
    assert set(frame["source_uid"]).issubset(set(weak))
    assert (frame["is_synthetic"] == 1).all()
    assert audit["parameters"]["synthetic_uid_rule"] == "max_raw_uid+1+window_index"
    assert audit["parameters"]["synthetic_uid_start"] == start


def test_usetimes_are_optional_and_preserved():
    raw = _make_raw(with_usetimes=True)
    template = _make_template(raw, with_usetimes=True)
    weak = [101, 102]

    frame, audit = simulate_training_views(raw, template, weak, seed=42)
    expected = _weak_template_rows(template, weak)
    assert "usetimes" in frame.columns
    assert audit["parameters"]["template_has_usetimes"] is True
    for (_, output), (_, source) in zip(frame.iterrows(), expected.iterrows()):
        assert output["usetimes"] == source["usetimes"]


def test_synthetic_namespace_cannot_collide_with_heldout_identifiers():
    raw=_make_raw();raw.loc[raw.fold==0,'uid']=105
    template=_make_template(raw)
    frame,audit=simulate_training_views(raw,template,[101,102])
    assert frame.uid.min()==106
    assert set(frame.uid).isdisjoint(set(raw.uid))
    assert audit['invariants']['synthetic_uids_disjoint_from_all_real_uids']


def test_weak_uids_empty_fold0_or_unknown_are_rejected():
    raw = _make_raw()
    template = _make_template(raw)

    with pytest.raises(ValueError, match="weak_uids"):
        simulate_training_views(raw, template, [], seed=42)
    with pytest.raises(ValueError, match="fold0"):
        simulate_training_views(raw, template, [101, 9], seed=42)
    with pytest.raises(ValueError, match="not present in raw"):
        simulate_training_views(raw, template, [999], seed=42)


def test_fold0_template_row_is_rejected():
    raw = _make_raw()
    template = _make_template(raw)
    bad = template.copy()
    bad.loc[bad.index[0], "fold"] = 0
    with pytest.raises(ValueError, match="folds 1-4"):
        simulate_training_views(raw, bad, [101, 102], seed=42)


def test_template_target_and_mask_violations_are_rejected():
    raw = _make_raw()
    template = _make_template(raw)
    first = template.index[template["uid"] == 101][0]
    target_position = int(np.flatnonzero(np.asarray(_ints(template.loc[first, "selectmasks"])) == 1)[0])

    no_target = template.copy()
    no_target.loc[first, "selectmasks"] = ",".join([str(PAD)] * LENGTH)
    with pytest.raises(ValueError, match="exactly one selectmask=1"):
        simulate_training_views(raw, no_target, [101, 102], seed=42)

    two_targets = template.copy()
    two_targets.loc[first, "selectmasks"] = _replace_tokens(
        two_targets.loc[first, "selectmasks"], {0: 1}
    )
    with pytest.raises(ValueError, match="exactly one selectmask=1"):
        simulate_training_views(raw, two_targets, [101, 102], seed=42)

    bad_mask_value = template.copy()
    bad_mask_value.loc[first, "selectmasks"] = _replace_tokens(
        bad_mask_value.loc[first, "selectmasks"], {0: 0}
    )
    with pytest.raises(ValueError, match="only contain 1 and -1"):
        simulate_training_views(raw, bad_mask_value, [101, 102], seed=42)

    records = _raw_records(raw)
    bad_rows = _make_template(raw)
    # Target at the first real position (two real events, target position 0).
    first_target_row = _template_row_from_positions(records, 101, [1, 2], 0)
    # Target in the middle of three real events.
    middle_target_row = _template_row_from_positions(records, 101, [1, 2, 3], 1)
    for row, match in (
        (first_target_row, "must not be the first"),
        (middle_target_row, "last real position"),
    ):
        bad_rows = pd.concat([bad_rows, pd.DataFrame([row])], ignore_index=True)
        with pytest.raises(ValueError, match=match):
            simulate_training_views(raw, bad_rows, [101, 102], seed=42)
        bad_rows = _make_template(raw)

    assert target_position >= 1


def test_template_content_lengths_and_history_are_validated():
    raw = _make_raw()
    template = _make_template(raw)
    first = template.index[template["uid"] == 101][0]

    wrong_question = template.copy()
    wrong_question.loc[first, "questions"] = _replace_tokens(
        wrong_question.loc[first, "questions"], {0: 999999}
    )
    with pytest.raises(ValueError, match="does not match raw"):
        simulate_training_views(raw, wrong_question, [101, 102], seed=42)

    wrong_response = template.copy()
    responses = _ints(wrong_response.loc[first, "responses"])
    target_position = int(
        np.flatnonzero(np.asarray(_ints(wrong_response.loc[first, "selectmasks"])) == 1)[0]
    )
    wrong_response.loc[first, "responses"] = _replace_tokens(
        wrong_response.loc[first, "responses"],
        {target_position: 1 - responses[target_position]},
    )
    with pytest.raises(ValueError, match="real response"):
        simulate_training_views(raw, wrong_response, [101, 102], seed=42)

    wrong_length = template.copy()
    wrong_length.loc[first, "questions"] = ",".join(
        str(wrong_length.loc[first, "questions"]).split(",")[:-1]
    )
    with pytest.raises(ValueError, match="inconsistent field lengths"):
        simulate_training_views(raw, wrong_length, [101, 102], seed=42)

    wrong_history = template.copy()
    source = _ints(wrong_history.loc[first, "source_qidx"])
    wrong_history.loc[first, "source_qidx"] = _replace_tokens(
        wrong_history.loc[first, "source_qidx"], {0: source[1], 1: source[0]}
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate_training_views(raw, wrong_history, [101, 102], seed=42)

    bad_padding = template.copy()
    bad_padding.loc[first, "questions"] = _replace_tokens(
        bad_padding.loc[first, "questions"], {LENGTH - 1: 123}
    )
    with pytest.raises(ValueError, match="not padded"):
        simulate_training_views(raw, bad_padding, [101, 102], seed=42)

    wrong_fold = template.copy()
    wrong_fold.loc[first, "fold"] = 2
    with pytest.raises(ValueError, match="fold does not match raw"):
        simulate_training_views(raw, wrong_fold, [101, 102], seed=42)


def test_no_matching_template_rows_is_rejected():
    raw = _make_raw()
    template = _make_template(raw)
    with pytest.raises(ValueError, match="no template rows"):
        simulate_training_views(raw, template, [104], seed=42)
