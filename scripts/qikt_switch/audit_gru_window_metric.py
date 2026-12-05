#!/usr/bin/env python3
"""CPU-only audit of QIKT dual-GRU validation window predictions.

The tool does not load a model, does not read formal test files, and does not
write an ``all_results.json``.  It validates the exported validation TSV against
the complete validation CSV, then audits two things separately:

1. A sampled native-preprocessing comparison: ``generate_window_sequences`` +
   ``KTQueDataset`` versus ``QuestionWindows`` tensors/masks.
2. The native ``late_fusion`` mean rule for QIKT's one-score-per-question
   output, including four-decimal rounding boundaries.

The resulting ``late_mean_reference_auc`` is a *QIKT singleton adaptation audit*,
not a verified native full-chain ``windowauclate_mean``.  In particular the
native que loader does not provide the ``qidxs``/``rests``/``orirow`` fields
required by ``evaluate_question``, and the que test branch does not construct a
question-window loader.  Therefore ``native_full_pipeline_verified`` stays
``False`` unless there is conclusive evidence to the contrary.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# This audit is CPU-only.  Set this before any lazy torch/pykt import so that
# torch does not create a CUDA context merely because a GPU is present.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

REQUIRED_PREDICTION_COLUMNS = (
    "orirow",
    "qidx",
    "late_trues",
    "late_mean",
    "questions",
    "concepts",
)
NATIVE_DATASET_FIELDS = (
    "qseqs",
    "shft_qseqs",
    "cseqs",
    "shft_cseqs",
    "rseqs",
    "shft_rseqs",
    "masks",
    "smasks",
)
NATIVE_TIMESTAMP_FIELDS = ("tseqs", "shft_tseqs")
NATIVE_QUESTION_REQUIRED_FIELDS = ("qidxs", "rests", "orirow")
ROUNDING_BOUNDARY_SCORES = (
    0.0,
    0.00004,
    0.00005,
    0.000049,
    0.12344,
    0.12345,
    0.123449,
    0.49995,
    0.5,
    0.50005,
    0.99994,
    0.99995,
    1.0,
)

CODE_EVIDENCE = [
    {
        "path": "scripts/qikt_switch/evaluate_window.py",
        "lines": "23-55",
        "fact": (
            "QuestionWindows builds the first window with stop=min(n,maxlen) and "
            "all valid shifted targets, then one window per later stop; later "
            "windows select only index size-2 (the final question)."
        ),
    },
    {
        "path": "scripts/qikt_switch/evaluate_window.py",
        "lines": "101-130",
        "fact": (
            "The export stores one row per selected question with unrounded "
            "late_mean, groups by (orirow,qidx) with mean fusion, recomputes AUC, "
            "and writes validation_window_auc for validation source."
        ),
    },
    {
        "path": "examples/wandb_predict.py",
        "lines": "103-119",
        "fact": (
            "Native window question AUC is emitted as dres['windowauc'+key]; the "
            "question-window branch is skipped when test_question_window_loader is "
            "None, which is the que_type_models path here."
        ),
    },
    {
        "path": "pykt/models/evaluate_model.py",
        "lines": "944-964",
        "fact": (
            "late_fusion writes late_mean as round(float(curdf['preds'].mean()),4); "
            "for a single QIKT question score this is a rounded singleton mean."
        ),
    },
    {
        "path": "pykt/models/evaluate_model.py",
        "lines": "966-999,1271-1541",
        "fact": (
            "evaluate_question groups by qidx, applies late_fusion, concatenates "
            "late_trues/late_mean and computes safe_roc_auc; it also assumes "
            "dqtest has qidxs, rests and orirow."
        ),
    },
    {
        "path": "pykt/datasets/init_dataset.py",
        "lines": "254-303,325-331",
        "fact": (
            "The que_type_models test branch sets test_question_dataset and "
            "test_question_window_dataset to None; only generic KTDataset-style "
            "paths construct question-window loaders."
        ),
    },
    {
        "path": "pykt/datasets/que_data_loader.py",
        "lines": "236-301",
        "fact": (
            "KTQueDataset.__getitem__ returns uid, sequences, masks and smasks; it "
            "does not return qidxs, rests or orirow."
        ),
    },
    {
        "path": "pykt/preprocess/split_datasets_que.py",
        "lines": "52-91,194-212",
        "fact": (
            "generate_window_sequences emits the first maxlen window and then "
            "last-position-only windows; split_datasets_que writes the test window "
            "file but not a test-question-window quelevel file in other_config."
        ),
    },
    {
        "path": "pykt/config/config.py",
        "lines": "1-5",
        "fact": "qikt_mamba is in que_type_models and is not in hasearly.",
    },
    {
        "path": "pykt/models/qikt_mamba.py",
        "lines": "127-129,259-262,295-297,487-569",
        "fact": (
            "version in {'lstm','gru'} uses two independent nn.GRU branches; "
            "predict_one_step applies the joint question/concept heads and returns "
            "one fused probability per question state."
        ),
    },
    {
        "path": "pykt/models/qikt_mamba.py",
        "lines": "205-214",
        "fact": (
            "Concept-head outputs are fused over the KCs present in cshft, so a "
            "question remains one prediction rather than one row per KC."
        ),
    },
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _coerce_int(value: Any, name: str) -> int:
    text = "" if value is None else str(value).strip()
    if text in {"", "nan", "None", "<NA>"}:
        raise ValueError(f"{name} is empty or missing")
    try:
        number = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric: {value!r}") from exc
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _parse_int_list(value: Any, name: str) -> list[int]:
    text = "" if value is None else str(value).strip()
    if text in {"", "nan", "None", "<NA>"}:
        raise ValueError(f"{name} is empty")
    try:
        return [int(part) for part in text.split(",")]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} contains a non-integer: {value!r}") from exc


def _parse_concepts(value: Any, name: str) -> list[list[int]]:
    text = "" if value is None else str(value).strip()
    if text in {"", "nan", "None", "<NA>"}:
        raise ValueError(f"{name} is empty")
    result: list[list[int]] = []
    for token in text.split(","):
        token = token.strip()
        if token in {"", "-1"}:
            result.append([])
            continue
        try:
            ids = [int(part) for part in token.split("_") if part.strip() != ""]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} has a malformed concept: {token!r}") from exc
        if any(item < 0 for item in ids):
            raise ValueError(f"{name} has a negative concept id: {token!r}")
        result.append(ids)
    return result


def _load_raw(path: Path, fold: int) -> tuple[pd.DataFrame, dict[int, dict[str, Any]], list[dict[str, Any]]]:
    frame = pd.read_csv(path)
    required = {"fold", "uid", "questions", "concepts", "responses"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"raw CSV is missing columns: {missing}")

    folds = pd.to_numeric(frame["fold"], errors="coerce")
    selected = frame.loc[folds == int(fold)].copy()
    if selected.empty:
        available = sorted(
            {int(value) for value in folds.dropna().unique()}
        )
        raise ValueError(f"no raw sequences for fold {fold}; available folds={available}")
    if not selected["uid"].is_unique:
        raise ValueError("raw validation CSV contains duplicate uid values")
    if selected.empty:
        raise ValueError("raw validation CSV has no rows for the requested fold")

    has_timestamps = "timestamps" in selected.columns
    records: dict[int, dict[str, Any]] = {}
    excluded_short: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        uid = _coerce_int(row.uid, "uid")
        questions = _parse_int_list(row.questions, f"uid={uid} questions")
        responses = _parse_int_list(row.responses, f"uid={uid} responses")
        concepts = _parse_concepts(row.concepts, f"uid={uid} concepts")
        if not (len(questions) == len(responses) == len(concepts)):
            raise ValueError(
                f"uid={uid} has misaligned questions/responses/concepts: "
                f"{len(questions)}/{len(responses)}/{len(concepts)}"
            )
        if any(item < 0 for item in questions):
            raise ValueError(f"uid={uid} has a negative question id")
        if any(item not in (0, 1) for item in responses):
            raise ValueError(f"uid={uid} has a non-binary response")
        timestamps: Optional[list[int]] = None
        if has_timestamps:
            raw_timestamps = getattr(row, "timestamps", None)
            if raw_timestamps is not None and str(raw_timestamps).strip() not in {
                "",
                "nan",
                "None",
                "<NA>",
            }:
                timestamps = _parse_int_list(raw_timestamps, f"uid={uid} timestamps")
                if len(timestamps) != len(questions):
                    raise ValueError(
                        f"uid={uid} timestamp alignment differs: "
                        f"{len(timestamps)} != {len(questions)}"
                    )
        max_concepts = max((len(values) for values in concepts), default=0)
        record = {
            "uid": uid,
            "n": len(questions),
            "questions": str(row.questions),
            "concepts": str(row.concepts),
            "responses": str(row.responses),
            "timestamps": None if timestamps is None else str(row.timestamps),
            "q": questions,
            "r": responses,
            "c": concepts,
            "t": timestamps,
            "max_concepts": max_concepts,
        }
        if len(questions) < 3:
            excluded_short.append({"uid": uid, "n": len(questions)})
            continue
        records[uid] = record

    if not records:
        raise ValueError("raw validation fold has no sequence with at least 3 interactions")
    timestamp_states = {record["timestamps"] is not None for record in records.values()}
    if len(timestamp_states) > 1:
        raise ValueError(
            "raw validation fold mixes sequences with and without timestamps; "
            "the native comparison requires a consistent timestamp column"
        )
    return frame, records, excluded_short


def _load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype={"questions": str, "concepts": str})
    missing = [column for column in REQUIRED_PREDICTION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"predictions TSV is missing columns: {missing}")
    if frame.empty:
        raise ValueError("predictions TSV is empty")

    rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        uid = _coerce_int(row["orirow"], f"predictions row {index} orirow")
        qidx = _coerce_int(row["qidx"], f"predictions row {index} qidx")
        label = _coerce_int(row["late_trues"], f"predictions row {index} late_trues")
        if label not in (0, 1):
            raise ValueError(f"predictions row {index} has non-binary late_trues={label}")
        try:
            score = float(row["late_mean"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"predictions row {index} has non-numeric late_mean={row['late_mean']!r}"
            ) from exc
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(
                f"predictions row {index} has out-of-range late_mean={score!r}"
            )
        for column in ("questions", "concepts"):
            value = row[column]
            if value is None or str(value).strip() in {"", "nan", "None", "<NA>"}:
                raise ValueError(f"predictions row {index} has empty {column}")
        rows.append(
            {
                "orirow": uid,
                "qidx": qidx,
                "late_trues": label,
                "late_mean": score,
                "questions": str(row["questions"]),
                "concepts": str(row["concepts"]),
            }
        )
    result = pd.DataFrame(rows)
    if result.duplicated(["orirow", "qidx"]).any():
        duplicate = result.loc[result.duplicated(["orirow", "qidx"], keep=False)]
        raise ValueError(
            "duplicate prediction keys: "
            + str(duplicate[["orirow", "qidx"]].head(5).to_dict("records"))
        )
    return result


def _validate_predictions(
    records: dict[int, dict[str, Any]], predictions: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    predicted_uids = {int(value) for value in predictions["orirow"].unique()}
    expected_uids = set(records)
    missing_uids = sorted(expected_uids - predicted_uids)
    extra_uids = sorted(predicted_uids - expected_uids)
    if missing_uids or extra_uids:
        raise ValueError(
            "prediction uid coverage differs from raw validation fold: "
            f"missing={missing_uids[:10]} extra={extra_uids[:10]}"
        )

    groups = {int(uid): group.sort_values("qidx") for uid, group in predictions.groupby("orirow")}
    for uid in sorted(expected_uids):
        record = records[uid]
        expected_qidx = list(range(1, record["n"]))
        got_qidx = [int(value) for value in groups[uid]["qidx"].tolist()]
        if got_qidx != expected_qidx:
            missing = sorted(set(expected_qidx) - set(got_qidx))
            extra = sorted(set(got_qidx) - set(expected_qidx))
            raise ValueError(
                f"uid={uid} qidx coverage must be exactly 1..{record['n'] - 1} once: "
                f"missing={missing[:8]} extra={extra[:8]}"
            )

        for row in groups[uid].itertuples(index=False):
            qidx = int(row.qidx)
            expected_label = int(record["r"][qidx])
            if int(row.late_trues) != expected_label:
                raise ValueError(
                    f"label mismatch uid={uid} qidx={qidx}: "
                    f"predictions={int(row.late_trues)} raw={expected_label}"
                )

            expected_question = int(record["q"][qidx])
            try:
                question_tokens = [
                    int(token) for token in str(row.questions).split(",") if token.strip()
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"malformed questions for uid={uid} qidx={qidx}: {row.questions!r}"
                ) from exc
            if not question_tokens or any(token != expected_question for token in question_tokens):
                raise ValueError(
                    f"question mismatch uid={uid} qidx={qidx}: "
                    f"predictions={row.questions!r} raw={expected_question}"
                )
            expected_kcs = record["c"][qidx]
            allowed_question_tokens = {1, max(1, len(expected_kcs))}
            if len(question_tokens) not in allowed_question_tokens:
                raise ValueError(
                    f"question serialization count mismatch uid={uid} qidx={qidx}: "
                    f"{len(question_tokens)} tokens for {len(expected_kcs)} KCs"
                )

            try:
                concept_tokens: list[int] = []
                for token in str(row.concepts).split(","):
                    concept_tokens.extend(
                        int(part) for part in token.split("_") if part.strip()
                    )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"malformed concepts for uid={uid} qidx={qidx}: {row.concepts!r}"
                ) from exc
            if sorted(concept_tokens) != sorted(expected_kcs):
                raise ValueError(
                    f"concept mismatch uid={uid} qidx={qidx}: "
                    f"predictions={row.concepts!r} raw={expected_kcs}"
                )

    aligned = predictions.copy()
    aligned["orirow"] = aligned["orirow"].astype(int)
    aligned["qidx"] = aligned["qidx"].astype(int)
    aligned["late_trues"] = aligned["late_trues"].astype(int)
    aligned["late_mean"] = aligned["late_mean"].astype(float)
    aligned = aligned.sort_values(["orirow", "qidx"], kind="mergesort").reset_index(drop=True)

    alignment = {
        "prediction_rows": int(len(aligned)),
        "uids": int(len(expected_uids)),
        "expected_events": int(sum(record["n"] - 1 for record in records.values())),
        "missing_keys": 0,
        "unexpected_keys": 0,
        "duplicate_keys": 0,
        "label_mismatches": 0,
        "question_mismatches": 0,
        "concept_mismatches": 0,
        "qidx_coverage": "exactly 1..n-1 once per uid (first question is not a target)",
        "labels_from_raw": True,
        "questions_and_kcs_from_raw": True,
        "extra_prediction_uid_count": 0,
        "missing_prediction_uid_count": 0,
    }
    return aligned, alignment


def _select_representatives(
    records: dict[int, dict[str, Any]], limit: int, maxlen: int
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    if limit < 1:
        raise ValueError("max-reference-sequences must be positive")
    ordered = sorted(records.values(), key=lambda item: item["uid"])
    selected: list[dict[str, Any]] = []
    reasons: dict[int, str] = {}

    def add(record: dict[str, Any], reason: str) -> None:
        if len(selected) >= limit:
            return
        if any(item["uid"] == record["uid"] for item in selected):
            return
        selected.append(record)
        reasons[int(record["uid"])] = reason

    add(
        max(ordered, key=lambda item: (item["n"], item["max_concepts"], -item["uid"])),
        "longest_sequence",
    )
    add(
        min(ordered, key=lambda item: (item["n"], -item["max_concepts"], item["uid"])),
        "shortest_sequence",
    )
    add(
        max(ordered, key=lambda item: (item["max_concepts"], item["n"], -item["uid"])),
        "most_kcs",
    )
    long_records = [item for item in ordered if item["n"] > maxlen]
    if long_records:
        add(max(long_records, key=lambda item: (item["n"], -item["uid"])), "over_maxlen")
    boundary_records = [item for item in ordered if item["n"] == maxlen]
    if boundary_records:
        add(boundary_records[0], "at_maxlen")

    lengths = sorted({item["n"] for item in ordered})
    if len(selected) < limit:
        for fraction in np.linspace(0.0, 1.0, min(limit, len(lengths))):
            target = lengths[int(round(fraction * (len(lengths) - 1)))]
            candidate = min(
                ordered,
                key=lambda item: (abs(item["n"] - target), item["uid"]),
            )
            add(candidate, f"length_quantile_{float(fraction):.2f}")

    for record in ordered:
        if len(selected) >= limit:
            break
        add(record, "fill")
    return selected, reasons


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _small_values(value: Any) -> list[Any]:
    return _to_numpy(value).ravel()[:8].tolist()


def _native_reference_check(
    records: dict[int, dict[str, Any]],
    selected: list[dict[str, Any]],
    reasons: dict[int, str],
    fold: int,
    maxlen: int,
    max_concepts: int,
    max_concept_id: int,
    output_dir: Path,
    population_windows: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "requested": True,
        "available": False,
        "selected_sequences": [
            {
                "uid": int(record["uid"]),
                "n": int(record["n"]),
                "max_concepts": int(record["max_concepts"]),
                "reason": reasons.get(int(record["uid"])),
            }
            for record in selected
        ],
        "population_sequences": int(len(records)),
        "population_windows": int(population_windows),
        "coverage": {
            "sampled_sequences": int(len(selected)),
            "sampled_fraction": float(len(selected) / len(records)),
            "full_population_verified": False,
        },
        "fields_checked": list(NATIVE_DATASET_FIELDS),
        "all_tensor_fields_equal": False,
        "mismatches": [],
        "native_dataset_fields": [],
        "native_dataset_missing_fields": [],
        "limitations": (
            "Only representative sequences are checked. All validation sequences, "
            "all windows, and the native evaluate_question path are not verified."
        ),
    }
    log = io.StringIO()
    try:
        for entry in (str(ROOT), str(HERE)):
            if entry not in sys.path:
                sys.path.insert(0, entry)
        with contextlib.redirect_stdout(log):
            from evaluate_window import QuestionWindows
            from pykt.datasets.que_data_loader import KTQueDataset
            from pykt.preprocess.split_datasets_que import generate_window_sequences

            block_rows = []
            timestamp_values = [record["timestamps"] for record in selected]
            if any(value is not None for value in timestamp_values) and not all(
                value is not None for value in timestamp_values
            ):
                raise ValueError("selected sequences disagree on timestamp availability")
            has_timestamps = all(value is not None for value in timestamp_values)
            for record in selected:
                row = {
                    "fold": int(fold),
                    "uid": int(record["uid"]),
                    "questions": record["questions"],
                    "concepts": record["concepts"],
                    "responses": record["responses"],
                }
                if has_timestamps:
                    row["timestamps"] = record["timestamps"]
                block_rows.append(row)
            block = pd.DataFrame(block_rows)
            stream = QuestionWindows(block, maxlen, max_concepts)
            native_rows = generate_window_sequences(block, list(block.columns), maxlen)
            with tempfile.TemporaryDirectory(prefix="native_ref_", dir=str(output_dir)) as tmp:
                native_path = Path(tmp) / "representative_windows.csv"
                native_rows.to_csv(native_path, index=False)
                native = KTQueDataset(
                    str(native_path),
                    ["questions", "concepts"],
                    [int(fold)],
                    max(1, int(max_concept_id) + 1),
                    int(max_concepts),
                    mode="test",
                )
                if len(stream) != len(native):
                    raise ValueError(
                        f"window count differs: QuestionWindows={len(stream)} native={len(native)}"
                    )

                fields = list(NATIVE_DATASET_FIELDS)
                if has_timestamps:
                    fields.extend(NATIVE_TIMESTAMP_FIELDS)
                result["fields_checked"] = fields
                result["native_dataset_fields"] = sorted(native[0].keys())
                result["native_dataset_missing_fields"] = [
                    field
                    for field in NATIVE_QUESTION_REQUIRED_FIELDS
                    if field not in native[0]
                ]

                mismatches: list[dict[str, Any]] = []
                covered: dict[int, list[int]] = {
                    int(record["uid"]): [] for record in selected
                }
                per_sequence: dict[int, dict[str, Any]] = {
                    int(record["uid"]): {
                        "uid": int(record["uid"]),
                        "n": int(record["n"]),
                        "max_concepts": int(record["max_concepts"]),
                        "reason": reasons.get(int(record["uid"])),
                        "windows": 0,
                        "targets": 0,
                        "fields_equal": True,
                        "coverage_exact": False,
                    }
                    for record in selected
                }
                targets_checked = 0
                for index in range(len(stream)):
                    streamed, meta = stream[index]
                    native_row = native[index]
                    uid = int(meta["orirow"])
                    sequence = records[uid]
                    sequence_result = per_sequence[uid]
                    sequence_result["windows"] += 1

                    for field in fields:
                        if field not in native_row:
                            mismatch = {
                                "uid": uid,
                                "window_index": index,
                                "field": field,
                                "kind": "missing_native_field",
                            }
                            mismatches.append(mismatch)
                            sequence_result["fields_equal"] = False
                            continue
                        streamed_value = _to_numpy(streamed[field])
                        native_value = _to_numpy(native_row[field])
                        if streamed_value.shape != native_value.shape or not np.array_equal(
                            streamed_value, native_value
                        ):
                            mismatch = {
                                "uid": uid,
                                "window_index": index,
                                "field": field,
                                "kind": "value_mismatch",
                                "streamed_shape": list(streamed_value.shape),
                                "native_shape": list(native_value.shape),
                                "streamed_head": _small_values(streamed[field]),
                                "native_head": _small_values(native_row[field]),
                            }
                            mismatches.append(mismatch)
                            sequence_result["fields_equal"] = False

                    streamed_smask = _to_numpy(streamed["smasks"]).astype(bool)
                    native_smask = _to_numpy(native_row["smasks"]).astype(bool)
                    selected_keys = [
                        int(value)
                        for value in _to_numpy(meta["qidx"])[streamed_smask].tolist()
                    ]
                    selected_labels = [
                        int(value)
                        for value in _to_numpy(streamed["shft_rseqs"])[streamed_smask].tolist()
                    ]
                    native_labels = [
                        int(value)
                        for value in _to_numpy(native_row["shft_rseqs"])[native_smask].tolist()
                    ]
                    expected_labels = [int(sequence["r"][key]) for key in selected_keys]
                    if selected_labels != native_labels or selected_labels != expected_labels:
                        mismatch = {
                            "uid": uid,
                            "window_index": index,
                            "field": "selected_labels",
                            "kind": "label_mismatch",
                            "selected_keys": selected_keys,
                            "streamed_labels": selected_labels,
                            "native_labels": native_labels,
                            "raw_labels": expected_labels,
                        }
                        mismatches.append(mismatch)
                        sequence_result["fields_equal"] = False

                    covered[uid].extend(selected_keys)
                    sequence_result["targets"] += len(selected_keys)
                    targets_checked += len(selected_keys)

                for uid, sequence_result in per_sequence.items():
                    expected = list(range(1, records[uid]["n"]))
                    sequence_result["coverage_exact"] = sorted(covered[uid]) == expected
                    if not sequence_result["coverage_exact"]:
                        mismatches.append(
                            {
                                "uid": uid,
                                "field": "target_coverage",
                                "kind": "coverage_mismatch",
                                "expected": expected,
                                "got": sorted(covered[uid]),
                            }
                        )

                result.update(
                    {
                        "available": True,
                        "windows_checked": int(len(stream)),
                        "targets_checked": int(targets_checked),
                        "all_tensor_fields_equal": not mismatches,
                        "mismatches": mismatches,
                        "per_sequence": list(per_sequence.values()),
                        "coverage": {
                            "sampled_sequences": int(len(selected)),
                            "sampled_windows": int(len(stream)),
                            "sampled_targets": int(targets_checked),
                            "population_sequences": int(len(records)),
                            "population_windows": int(population_windows),
                            "sampled_windows_fraction": float(
                                len(stream) / population_windows
                            )
                            if population_windows
                            else None,
                            "full_population_verified": False,
                        },
                    }
                )
    except Exception as exc:  # native imports/optional environment are audited, not hidden
        result.update(
            {
                "available": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "native_log_tail": log.getvalue()[-2000:],
            }
        )
    return result


def _native_rounding_check(scores: list[float]) -> dict[str, Any]:
    actual_scores = np.asarray(scores, dtype=float)
    if actual_scores.size > 16:
        indices = np.linspace(0, actual_scores.size - 1, 16).round().astype(int)
        sampled_actual = [float(value) for value in actual_scores[indices]]
    else:
        sampled_actual = [float(value) for value in actual_scores]
    unique_scores: list[float] = []
    for value in sampled_actual + list(ROUNDING_BOUNDARY_SCORES):
        numeric = float(value)
        if np.isfinite(numeric) and 0.0 <= numeric <= 1.0 and numeric not in unique_scores:
            unique_scores.append(numeric)
    result: dict[str, Any] = {
        "available": False,
        "rule": "late_fusion(dcur, DataFrame({'preds':[score]}), ['mean']) -> round(float(mean),4)",
        "actual_scores_available": int(actual_scores.size),
        "actual_scores_sampled": int(len(sampled_actual)),
        "scores_checked": len(unique_scores),
        "all_equal_to_quick_round": None,
        "max_abs_error": None,
        "examples": [],
        "quick_round_used_for_population": True,
    }
    try:
        for entry in (str(ROOT), str(HERE)):
            if entry not in sys.path:
                sys.path.insert(0, entry)
        from pykt.models.evaluate_model import late_fusion

        examples = []
        max_error = 0.0
        for score in unique_scores:
            dcur: dict[str, Any] = {}
            current = pd.DataFrame({"preds": [float(score)]})
            late_fusion(dcur, current, ["mean"])
            actual = float(dcur["late_mean"][0])
            expected = round(float(score), 4)
            error = abs(actual - expected)
            max_error = max(max_error, error)
            examples.append(
                {
                    "score": float(score),
                    "expected": float(expected),
                    "actual": float(actual),
                    "equal": bool(actual == expected),
                }
            )
        result.update(
            {
                "available": True,
                "all_equal_to_quick_round": bool(max_error == 0.0),
                "max_abs_error": float(max_error),
                "examples": examples,
            }
        )
    except Exception as exc:
        result.update({"error_type": type(exc).__name__, "error": str(exc)})
    return result


def _tie_stats(labels: np.ndarray, scores: np.ndarray) -> dict[str, int]:
    frame = pd.DataFrame({"label": labels.astype(int), "score": scores.astype(float)})
    grouped = frame.groupby("score", sort=False, dropna=False).agg(
        count=("label", "size"), positives=("label", "sum")
    )
    negatives = grouped["count"] - grouped["positives"]
    tie_groups = int((grouped["count"] > 1).sum())
    tie_pairs = int((grouped["count"] * (grouped["count"] - 1) // 2).sum())
    cross_label_tie_pairs = int((grouped["positives"] * negatives).sum())
    return {
        "unique_scores": int(len(grouped)),
        "tie_groups": tie_groups,
        "tie_pairs": tie_pairs,
        "cross_label_tie_pairs": cross_label_tie_pairs,
    }


def _auc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _rounding_effect(
    labels: np.ndarray, raw_scores: np.ndarray, rounded_scores: np.ndarray
) -> dict[str, Any]:
    raw_stats = _tie_stats(labels, raw_scores)
    rounded_stats = _tie_stats(labels, rounded_scores)
    frame = pd.DataFrame(
        {"raw": raw_scores, "rounded": rounded_scores, "label": labels.astype(int)}
    )
    mixed_groups = []
    mixed_group_count = 0
    for value, group in frame.groupby("rounded", sort=True):
        positives = int(group["label"].sum())
        negatives = int(len(group) - positives)
        if len(group) > 1:
            if positives and negatives:
                mixed_group_count += 1
                if len(mixed_groups) < 8:
                    mixed_groups.append(
                        {
                            "rounded_score": float(value),
                            "count": int(len(group)),
                            "positives": positives,
                            "negatives": negatives,
                            "raw_min": float(group["raw"].min()),
                            "raw_max": float(group["raw"].max()),
                        }
                    )
    raw_auc = _auc(labels, raw_scores)
    rounded_auc = _auc(labels, rounded_scores)
    delta = None if raw_auc is None or rounded_auc is None else float(rounded_auc - raw_auc)
    return {
        "groups": int(len(labels)),
        "singleton_groups": int(len(labels)),
        "groups_with_multiple_predictions": 0,
        "rule": "round(float(score),4) per QIKT singleton question group",
        "raw": raw_stats,
        "rounded": rounded_stats,
        "created_tie_pairs": int(rounded_stats["tie_pairs"] - raw_stats["tie_pairs"]),
        "created_cross_label_tie_pairs": int(
            rounded_stats["cross_label_tie_pairs"] - raw_stats["cross_label_tie_pairs"]
        ),
        "mixed_label_tie_groups": int(mixed_group_count),
        "score_changed_count": int(np.count_nonzero(raw_scores != rounded_scores)),
        "max_abs_rounding_change": float(
            np.max(np.abs(raw_scores - rounded_scores)) if len(raw_scores) else 0.0
        ),
        "raw_auc": raw_auc,
        "rounded_auc": rounded_auc,
        "auc_delta": delta,
        "rounding_changes_auc": bool(delta is not None and delta != 0.0),
        "mixed_label_tie_examples": mixed_groups,
    }


def _code_hashes() -> dict[str, str]:
    paths = [
        Path(__file__),
        ROOT / "scripts/qikt_switch/evaluate_window.py",
        ROOT / "scripts/qikt_switch/evaluate_validation.py",
        ROOT / "examples/wandb_predict.py",
        ROOT / "pykt/models/evaluate_model.py",
        ROOT / "pykt/datasets/init_dataset.py",
        ROOT / "pykt/datasets/que_data_loader.py",
        ROOT / "pykt/config/config.py",
        ROOT / "pykt/preprocess/split_datasets_que.py",
        ROOT / "pykt/models/qikt_mamba.py",
    ]
    result = {}
    for path in paths:
        try:
            relative = str(path.resolve().relative_to(ROOT))
        except ValueError:
            relative = str(path.resolve())
        result[relative] = _sha256_file(path) if path.is_file() else "MISSING"
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    temporary.replace(path)


def run_audit(
    predictions_path: Path,
    raw_path: Path,
    fold: int = 0,
    output_dir: Path = Path("logs/gru_data_v2_metric_audit"),
    max_reference_sequences: int = 8,
    maxlen: int = 200,
    max_concepts: Optional[int] = None,
    check_native: bool = True,
) -> dict[str, Any]:
    """Run the CPU audit and write ``audit.json``.

    ``check_native=False`` is intended for synthetic unit tests or hosts without
    pykt; it still validates the TSV against raw and computes the singleton
    rounding reference with Python's ``round`` but marks native verification as
    unavailable.
    """
    predictions_path = Path(predictions_path).resolve()
    raw_path = Path(raw_path).resolve()
    output_dir = Path(output_dir).resolve()
    if maxlen < 3:
        raise ValueError("maxlen must be at least 3")
    if max_reference_sequences < 1:
        raise ValueError("max-reference-sequences must be positive")
    if not predictions_path.is_file():
        raise FileNotFoundError(f"missing predictions TSV: {predictions_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"missing raw CSV: {raw_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_frame, records, excluded_short = _load_raw(raw_path, int(fold))
    predictions = _load_predictions(predictions_path)
    aligned, alignment = _validate_predictions(records, predictions)
    fold_values = pd.to_numeric(raw_frame["fold"], errors="coerce")
    alignment["raw_sequences_in_fold"] = int((fold_values == int(fold)).sum())
    alignment["raw_sequences_in_scope"] = int(len(records))
    alignment["raw_short_sequences_excluded"] = int(len(excluded_short))
    alignment["raw_short_uid_examples"] = [
        int(item["uid"]) for item in excluded_short[:10]
    ]

    observed_max_concepts = max((record["max_concepts"] for record in records.values()), default=0)
    if max_concepts is None:
        max_concepts = observed_max_concepts
    if int(max_concepts) < observed_max_concepts:
        raise ValueError(
            f"max_concepts={max_concepts} is below the observed maximum "
            f"{observed_max_concepts}"
        )
    if int(max_concepts) < 1:
        raise ValueError("raw validation fold has no concepts")
    max_concepts = int(max_concepts)
    max_concept_id = max(
        (concept for record in records.values() for values in record["c"] for concept in values),
        default=-1,
    )

    labels = aligned["late_trues"].to_numpy(dtype=int)
    raw_scores = aligned["late_mean"].to_numpy(dtype=float)
    rounded_scores = np.asarray([round(float(value), 4) for value in raw_scores])
    original_pooled_auc = _auc(labels, raw_scores)
    late_mean_reference_auc = _auc(labels, rounded_scores)
    late_mean_delta = (
        None
        if original_pooled_auc is None or late_mean_reference_auc is None
        else float(late_mean_reference_auc - original_pooled_auc)
    )
    rounding_effect = _rounding_effect(labels, raw_scores, rounded_scores)

    population_windows = int(
        sum(
            1 if record["n"] <= maxlen else record["n"] - maxlen + 1
            for record in records.values()
        )
    )
    selected, reasons = _select_representatives(
        records, int(max_reference_sequences), int(maxlen)
    )
    if check_native:
        native_reference = _native_reference_check(
            records,
            selected,
            reasons,
            int(fold),
            int(maxlen),
            int(max_concepts),
            int(max_concept_id),
            output_dir,
            population_windows,
        )
        native_rounding = _native_rounding_check([float(value) for value in raw_scores])
    else:
        native_reference = {
            "requested": False,
            "available": False,
            "selected_sequences": [
                {
                    "uid": int(record["uid"]),
                    "n": int(record["n"]),
                    "max_concepts": int(record["max_concepts"]),
                    "reason": reasons.get(int(record["uid"])),
                }
                for record in selected
            ],
            "population_sequences": int(len(records)),
            "population_windows": int(population_windows),
            "coverage": {
                "sampled_sequences": int(len(selected)),
                "sampled_fraction": float(len(selected) / len(records)),
                "full_population_verified": False,
            },
            "all_tensor_fields_equal": None,
            "mismatches": [],
            "native_dataset_fields": [],
            "native_dataset_missing_fields": [],
            "note": "native reference check disabled by caller",
        }
        native_rounding = {
            "requested": False,
            "available": False,
            "rule": "round(float(score),4)",
            "scores_checked": 0,
            "all_equal_to_quick_round": None,
            "max_abs_error": None,
            "examples": [],
            "quick_round_used_for_population": True,
            "note": "native late_fusion check disabled by caller",
        }

    native_ok = (not check_native) or bool(
        native_reference.get("available")
        and native_reference.get("all_tensor_fields_equal")
    )
    rounding_ok = (not check_native) or bool(
        native_rounding.get("available")
        and native_rounding.get("all_equal_to_quick_round")
    )
    audit_passed = bool(native_ok and rounding_ok)

    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    native_que_missing = {
        "fact": (
            "The native que_type_models test path does not construct a "
            "question-window loader, and KTQueDataset rows do not expose the "
            "qidxs/rests/orirow fields that evaluate_question reads."
        ),
        "static_evidence": [
            {
                "path": "pykt/datasets/init_dataset.py",
                "lines": "254-303",
                "fact": (
                    "que_type_models branch sets test_question_dataset and "
                    "test_question_window_dataset to None."
                ),
            },
            {
                "path": "pykt/datasets/init_dataset.py",
                "lines": "325-331",
                "fact": (
                    "question loaders are constructed only when the corresponding "
                    "datasets are not None; the que branch leaves both None."
                ),
            },
            {
                "path": "pykt/datasets/que_data_loader.py",
                "lines": "236-301",
                "fact": "KTQueDataset.__getitem__ does not return qidxs, rests or orirow.",
            },
            {
                "path": "pykt/models/evaluate_model.py",
                "lines": "1331",
                "fact": "evaluate_question reads dqtest['qidxs'], dqtest['rests'] and dqtest['orirow'].",
            },
            {
                "path": "examples/wandb_predict.py",
                "lines": "112-119",
                "fact": (
                    "windowauc keys are emitted only when test_question_window_loader "
                    "is not None."
                ),
            },
        ],
        "evaluate_question_required_fields": [
            "dqtest['qidxs']",
            "dqtest['rests']",
            "dqtest['orirow']",
        ],
        "probe": {
            "native_dataset_fields": native_reference.get("native_dataset_fields", []),
            "native_dataset_missing_fields": native_reference.get(
                "native_dataset_missing_fields", []
            ),
            "verified_by_runtime_probe": bool(
                native_reference.get("available")
                and native_reference.get("native_dataset_missing_fields")
            ),
        },
        "consequence": (
            "Even if a generic question-window loader were forced for QIKT, "
            "evaluate_question would not receive the fields it requires. This audit "
            "therefore does not run or claim the native full late-fusion chain."
        ),
    }

    report: dict[str, Any] = {
        "schema": "gru_window_metric_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tool": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "command": list(sys.argv),
        "cwd": str(Path.cwd()),
        "python": platform.python_version(),
        "split": "development",
        "formal_test_evaluated": False,
        "test_files_read": [],
        "gpu_used": False,
        "model_rerun": False,
        "inputs": {
            "predictions": str(predictions_path),
            "raw": str(raw_path),
            "fold": int(fold),
            "maxlen": int(maxlen),
            "max_concepts": int(max_concepts),
            "max_reference_sequences": int(max_reference_sequences),
            "input_sha256": {
                "predictions": _sha256_file(predictions_path),
                "raw": _sha256_file(raw_path),
            },
            "code_sha256": _code_hashes(),
        },
        "alignment": alignment,
        "original_pooled": {
            "auc": original_pooled_auc,
            "events": int(len(aligned)),
            "uids": int(len(records)),
            "positives": positives,
            "negatives": negatives,
            "score_column": "late_mean as exported (no four-decimal rounding)",
            "rounding_applied": False,
            "auc_function": "sklearn.metrics.roc_auc_score",
        },
        "original_pooled_auc": original_pooled_auc,
        "late_mean_reference": {
            "auc": late_mean_reference_auc,
            "events": int(len(aligned)),
            "score_rule": "round(float(score),4) for each QIKT singleton question group",
            "singleton_groups": int(len(aligned)),
            "groups_with_multiple_predictions": 0,
            "metric_scope": "QIKT singleton adaptation audit, not native full pipeline",
        },
        "late_mean_reference_auc": late_mean_reference_auc,
        "late_mean_reference_delta": late_mean_delta,
        "rounding_effect": rounding_effect,
        "native_rounding_check": native_rounding,
        "native_reference": native_reference,
        "native_que_path_missing_field": native_que_missing,
        "native_full_pipeline_verified": False,
        "native_full_pipeline_verified_reason": (
            "No native test_question_window_loader is constructed for the que path; "
            "KTQueDataset lacks qidxs/rests/orirow required by evaluate_question. "
            "Only sampled preprocessing tensors and the singleton late_fusion "
            "rounding rule were checked."
        ),
        "windowauclate_mean": None,
        "windowauclate_mean_note": (
            "Not computed or written to all_results.json. late_mean_reference_auc "
            "is a QIKT singleton adaptation audit, not the formal native "
            "windowauclate_mean field."
        ),
        "metric_scope": "development validation; existing predictions only",
        "audit_passed": audit_passed,
        "limitations": [
            "No model inference, GPU, training, tsp, or formal test access.",
            "Predictions are taken as existing input; their checkpoint provenance is not re-verified here.",
            "Native preprocessing equivalence is sampled on representative sequences, not exhaustive.",
            "The native que question-window loader/evaluate_question full chain was not run.",
            "The singleton late_mean reference is not proof of the formal all_results.json.windowauclate_mean.",
            "Four-decimal rounding can create score ties and therefore change pooled AUC; the observed delta is reported, not hidden.",
        ],
        "code_evidence": CODE_EVIDENCE,
    }
    _write_json(output_dir / "audit.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CPU audit of QIKT dual-GRU validation window predictions versus the "
            "native pykt late-fusion rounding rule. Writes only audit.json; never "
            "writes all_results.json."
        )
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-reference-sequences", type=int, default=8)
    parser.add_argument("--maxlen", type=int, default=200)
    parser.add_argument(
        "--max-concepts",
        type=int,
        default=None,
        help="maximum KCs per event; inferred from raw when omitted",
    )
    parser.add_argument(
        "--skip-native-reference",
        action="store_true",
        help="skip lazy pykt/native checks (for synthetic or pykt-free hosts)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_audit(
        predictions_path=args.predictions,
        raw_path=args.raw,
        fold=args.fold,
        output_dir=args.output,
        max_reference_sequences=args.max_reference_sequences,
        maxlen=args.maxlen,
        max_concepts=args.max_concepts,
        check_native=not args.skip_native_reference,
    )
    summary = {
        "audit_json": str((args.output / "audit.json").resolve()),
        "audit_passed": report["audit_passed"],
        "original_pooled_auc": report["original_pooled_auc"],
        "late_mean_reference_auc": report["late_mean_reference_auc"],
        "late_mean_reference_delta": report["late_mean_reference_delta"],
        "native_full_pipeline_verified": report["native_full_pipeline_verified"],
        "split": report["split"],
        "formal_test_evaluated": report["formal_test_evaluated"],
    }
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False), flush=True)
    return 0 if report["audit_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
