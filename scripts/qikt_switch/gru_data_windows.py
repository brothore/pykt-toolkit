"""Auditable training-data views for the QIKT dual-GRU data study.

The module deliberately has no ``pykt``/``torch`` dependency.  It turns the
complete ``train_valid_quelevel.csv`` frame into rows that the existing
``KTQueDataset`` can read, while retaining an absolute-qidx map for audit.

Supported modes
---------------
``boundary``
    Reproduce the original non-overlapping 200-question native target set
    exactly once, but replace the short native 200-question context with real
    prefix context.  ``history`` is the maximum number of new targets placed in
    one output window; the remaining capacity is filled with real prefix
    questions.  For example, with ``length=200, history=64`` a window has at
    most 64 targets and up to 136 real prefix questions.

``multiscale``
    One window per selected real target.  The target is always the last real
    position, so exactly that position receives ``selectmasks=1``; earlier
    positions are context only.  ``history`` is the maximum number of immediate
    preceding questions retained.  Also selects at most ten real targets per
    UID with a deterministic per-UID RNG, independent of ``history``.

``related``
    Uses exactly the same selected targets as ``multiscale`` for the same
    ``seed``.  Up to ``history`` prior events are retained, preferring events
    whose KC set intersects the target question's KC set, while always keeping
    the immediately preceding real event; when no prior event intersects, the
    last ``history`` contiguous events are used.

The output has ``length`` positions per field, ``-1`` padding, and
``selectmasks`` in ``{1, -1}``.  ``0`` is never used as an ignore value because
the project loader treats every non-``-1`` selectmask as selected.  The extra
``source_qidx`` column is ignored by ``KTQueDataset`` but preserves absolute
source positions for audit.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

PAD = -1
NATIVE_CHUNK = 200
NATIVE_MIN_TAIL = 3
MAX_MULTISCALE_TARGETS = 10
SUPPORTED_MODES = ("boundary", "multiscale", "related")
REQUIRED_COLUMNS = ("uid", "fold", "questions", "concepts", "responses", "timestamps")


class _Sequence:
    """Parsed complete sequence with both raw concept strings and KC sets."""

    __slots__ = (
        "uid",
        "fold",
        "questions",
        "concept_tokens",
        "concept_sets",
        "responses",
        "timestamps",
        "usetimes",
        "n",
    )

    def __init__(
        self,
        uid: int,
        fold: int,
        questions: List[int],
        concept_tokens: List[str],
        concept_sets: List[Set[int]],
        responses: List[int],
        timestamps: List[int],
        usetimes: Optional[List[int]],
    ) -> None:
        self.uid = int(uid)
        self.fold = int(fold)
        self.questions = questions
        self.concept_tokens = concept_tokens
        self.concept_sets = concept_sets
        self.responses = responses
        self.timestamps = timestamps
        self.usetimes = usetimes
        self.n = len(questions)


def _parse_int_field(value: Any, field: str, uid: int) -> List[int]:
    if value is None or (not isinstance(value, (list, tuple, np.ndarray)) and pd.isna(value)):
        raise ValueError(f"uid={uid} field {field!r} is missing")
    tokens = list(value) if isinstance(value, (list, tuple, np.ndarray)) else str(value).split(",")
    if not tokens:
        raise ValueError(f"uid={uid} field {field!r} is empty")
    try:
        return [int(token) for token in tokens]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"uid={uid} field {field!r} is not an integer list") from exc


def _parse_concept_field(value: Any, uid: int) -> Tuple[List[str], List[Set[int]]]:
    if value is None or (not isinstance(value, (list, tuple, np.ndarray)) and pd.isna(value)):
        raise ValueError(f"uid={uid} field 'concepts' is missing")
    tokens = list(value) if isinstance(value, (list, tuple, np.ndarray)) else str(value).split(",")
    if not tokens:
        raise ValueError(f"uid={uid} field 'concepts' is empty")
    concept_sets: List[Set[int]] = []
    for token in tokens:
        if token is None or str(token).strip() == "" or str(token) == "-1":
            raise ValueError(f"uid={uid} has an empty or padding concept token")
        pieces = str(token).split("_")
        try:
            ids = [int(piece) for piece in pieces]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"uid={uid} concept token {token!r} is not integer-based") from exc
        if any(identifier < 0 for identifier in ids):
            raise ValueError(f"uid={uid} concept token {token!r} contains a negative KC")
        concept_sets.append(set(ids))
    return [str(token) for token in tokens], concept_sets


def _parse_sequence(row: Any, has_usetimes: bool) -> _Sequence:
    uid = int(row["uid"])
    fold = int(row["fold"])
    questions = _parse_int_field(row["questions"], "questions", uid)
    concept_tokens, concept_sets = _parse_concept_field(row["concepts"], uid)
    responses = _parse_int_field(row["responses"], "responses", uid)
    timestamps = _parse_int_field(row["timestamps"], "timestamps", uid)
    usetimes = _parse_int_field(row["usetimes"], "usetimes", uid) if has_usetimes else None

    n = len(questions)
    if n == 0:
        raise ValueError(f"uid={uid} has an empty sequence")
    lengths = {
        "concepts": len(concept_tokens),
        "responses": len(responses),
        "timestamps": len(timestamps),
    }
    if usetimes is not None:
        lengths["usetimes"] = len(usetimes)
    bad = {name: size for name, size in lengths.items() if size != n}
    if bad:
        raise ValueError(f"uid={uid} has inconsistent field lengths: questions={n}, {bad}")
    if any(question < 0 for question in questions):
        raise ValueError(f"uid={uid} contains a negative question id")
    if any(response not in (0, 1) for response in responses):
        raise ValueError(f"uid={uid} responses must be 0/1")
    if any(timestamp < 0 for timestamp in timestamps):
        raise ValueError(f"uid={uid} contains a negative timestamp")
    return _Sequence(
        uid,
        fold,
        questions,
        concept_tokens,
        concept_sets,
        responses,
        timestamps,
        usetimes,
    )


def _native_chunks(n: int) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """Return native chunks and the number of dropped short-tail events.

    Each chunk is ``(chunk_start, chunk_end, target_lo, target_hi)`` where the
    target range is half-open.  This mirrors
    ``pykt/preprocess/split_datasets_que.generate_sequences``:
    full 200-question chunks score local positions 1..199, and a final tail is
    scored only when it has at least three questions (local positions 1..r-1).
    """
    chunks: List[Tuple[int, int, int, int]] = []
    offset = 0
    while n - offset >= NATIVE_CHUNK:
        end = offset + NATIVE_CHUNK
        chunks.append((offset, end, offset + 1, end))
        offset = end
    tail = n - offset
    dropped_tail_events = 0
    if tail >= NATIVE_MIN_TAIL:
        chunks.append((offset, n, offset + 1, n))
    else:
        dropped_tail_events = tail
    return chunks, dropped_tail_events


def _native_targets(n: int) -> Tuple[List[int], int]:
    chunks, dropped = _native_chunks(n)
    targets = [qidx for _, _, target_lo, target_hi in chunks for qidx in range(target_lo, target_hi)]
    return targets, dropped


def _select_targets(uid: int, candidates: Sequence[int], seed: int) -> List[int]:
    """Deterministically select at most ten real targets for one UID.

    Selection uses ``(seed, uid)`` only, never ``history`` or global row order,
    so different history views for the same seed have identical target sets.
    """
    values = [int(value) for value in candidates]
    if not values:
        return []
    if len(values) <= MAX_MULTISCALE_TARGETS:
        return values
    rng = np.random.default_rng([int(seed), int(uid)])
    picked = rng.choice(len(values), size=MAX_MULTISCALE_TARGETS, replace=False)
    return [values[int(index)] for index in sorted(int(index) for index in picked)]


def _boundary_records(
    sequence: _Sequence, length: int, history: int
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Build boundary windows covering every native target once.

    ``history`` caps the number of new targets per window.  The rest of the
    ``length`` budget is real prefix, capped at the available prefix and at
    ``length - target_count``.  Every target has at least one real prefix
    position because ``target_count <= history <= length - 1``.
    """
    target_block_size = min(int(history), int(length) - 1)
    chunks, dropped_tail_events = _native_chunks(sequence.n)
    records: List[Dict[str, Any]] = []
    for chunk_start, chunk_end, target_lo, target_hi in chunks:
        target = target_lo
        while target < target_hi:
            target_count = min(target_block_size, target_hi - target)
            available_prefix = min(target, length - target_count)
            if available_prefix < 1:
                raise AssertionError("boundary window would not retain real history")
            context = list(range(target - available_prefix, target))
            targets = list(range(target, target + target_count))
            records.append(
                {
                    "context_qidx": context,
                    "target_qidx": targets,
                    "native_chunk_start": int(chunk_start),
                    "native_chunk_end": int(chunk_end),
                }
            )
            target += target_count
    return records, dropped_tail_events, target_block_size


def _multiscale_records(
    sequence: _Sequence, length: int, history: int, selected_targets: Sequence[int]
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for target in selected_targets:
        target = int(target)
        context_count = min(int(history), target)
        context = list(range(target - context_count, target))
        records.append({"context_qidx": context, "target_qidx": [target]})
    return records


def _related_context(sequence: _Sequence, target: int, history: int) -> Tuple[List[int], str]:
    """Return related history qidx and the rule used.

    A prior event is related when its KC set intersects the target question's
    KC set.  If related events exist, the most recent related events are kept
    (up to ``history``), with the immediately preceding event forced in.  If
    none exist, the last ``history`` contiguous events are the fallback.
    """
    target_kcs = sequence.concept_sets[target]
    related = [
        qidx
        for qidx in range(max(0, target - 199), target)
        if sequence.concept_sets[qidx].intersection(target_kcs)
    ]
    if related:
        chosen = related[-history:]
        if target - 1 not in chosen:
            if len(chosen) >= history:
                chosen = chosen[1:] if history > 1 else []
            chosen.append(target - 1)
        chosen = sorted(set(chosen))
        rule = "kc_related" if any(
            sequence.concept_sets[qidx].intersection(target_kcs) for qidx in chosen
        ) else "recent_guarantee"
        return chosen, rule
    start = max(0, target - history)
    return list(range(start, target)), "recent_fallback"


def _related_records(
    sequence: _Sequence, length: int, history: int, selected_targets: Sequence[int]
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for target in selected_targets:
        target = int(target)
        context, rule = _related_context(sequence, target, history)
        records.append(
            {"context_qidx": context, "target_qidx": [target], "related_context_rule": rule}
        )
    return records


def _make_row(
    sequence: _Sequence,
    context_qidx: Sequence[int],
    target_qidx: Sequence[int],
    length: int,
    has_usetimes: bool,
) -> Tuple[Dict[str, Any], List[int]]:
    source = [int(qidx) for qidx in context_qidx] + [int(qidx) for qidx in target_qidx]
    size = len(source)
    if size > length:
        raise AssertionError(f"window for uid={sequence.uid} exceeds length={length}")
    pad = length - size
    local_targets = list(range(len(context_qidx), size))

    def pack(values: Sequence[Any]) -> str:
        tokens = [str(values[qidx]) for qidx in source]
        if pad:
            tokens.extend([str(PAD)] * pad)
        return ",".join(tokens)

    row: Dict[str, Any] = {
        "fold": int(sequence.fold),
        "uid": int(sequence.uid),
        "questions": pack(sequence.questions),
        "concepts": pack(sequence.concept_tokens),
        "responses": pack(sequence.responses),
        "timestamps": pack(sequence.timestamps),
    }
    if has_usetimes:
        if sequence.usetimes is None:
            raise AssertionError("usetimes column exists but sequence was not parsed with it")
        row["usetimes"] = pack(sequence.usetimes)
    selectmasks = [str(PAD)] * length
    for local_position in local_targets:
        selectmasks[local_position] = "1"
    row["selectmasks"] = ",".join(selectmasks)
    source_tokens = [str(qidx) for qidx in source]
    if pad:
        source_tokens.extend([str(PAD)] * pad)
    row["source_qidx"] = ",".join(source_tokens)
    return row, local_targets


def _normalise_folds(raw: pd.DataFrame, folds: Any) -> Tuple[List[int], pd.Series]:
    if isinstance(folds, (int, np.integer)):
        requested = [int(folds)]
    else:
        try:
            requested = [int(fold) for fold in folds]
        except (TypeError, ValueError) as exc:
            raise ValueError("folds must be an integer or an iterable of integers") from exc
    requested = sorted(set(requested))
    if not requested:
        raise ValueError("folds must contain at least one fold")
    if 0 in requested:
        raise ValueError("fold 0 is the validation fold and must not be used for training")
    fold_values = pd.to_numeric(raw["fold"], errors="coerce")
    if fold_values.isna().any():
        raise ValueError("raw fold column contains missing/non-numeric values")
    if (fold_values % 1 != 0).any():
        raise ValueError("raw fold column must contain integers")
    available = set(int(value) for value in fold_values.astype(int).unique())
    missing = sorted(set(requested) - available)
    if missing:
        raise ValueError(f"requested folds are absent from raw: {missing}")
    return requested, fold_values.astype(int)


def build_windows(
    raw: pd.DataFrame,
    folds: list[int],
    mode: str,
    length: int = 200,
    history: int = 199,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build an auditable training-data view from the complete que-level frame.

    Parameters
    ----------
    raw:
        Real ``train_valid_quelevel.csv`` frame.  Required columns are
        ``uid, fold, questions, concepts, responses, timestamps``; ``usetimes``
        is optional and is copied through when present.
    folds:
        Training folds to process.  Fold 0 (validation) is rejected explicitly;
        only rows whose fold is in this list are ever parsed or emitted.
    mode:
        ``boundary``, ``multiscale``, or ``related``.  Unsupported modes raise
        ``ValueError`` rather than guessing an interface.
    length:
        Output sequence length.  All emitted fields have exactly this length.
    history:
        Boundary: maximum number of new targets per output window.
        Multiscale/related: maximum number of history events retained.
        It is capped at ``min(history, length - 1, 199)``; the audit exposes
        both the requested and effective value.
    seed:
        Deterministic per-UID target-sampling seed for multiscale/related.

    Returns
    -------
    windows, audit:
        ``windows`` is directly readable by ``KTQueDataset``.  ``audit`` is
        JSON-serialisable and includes per-window context/target maps plus a
        complete per-target ``target_mapping`` list.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    missing_columns = [name for name in REQUIRED_COLUMNS if name not in raw.columns]
    if missing_columns:
        raise ValueError(f"raw is missing required columns: {missing_columns}")
    if raw.empty:
        raise ValueError("raw is empty")

    mode = str(mode)
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"unsupported mode {mode!r}; only {list(SUPPORTED_MODES)} are implemented"
        )

    length = int(length)
    history_requested = int(history)
    seed = int(seed)
    if length < 2:
        raise ValueError("length must be at least 2 (real history plus a target)")
    if length > 200:
        raise ValueError("length must be <= 200 (one output window holds at most 200 questions)")
    if history_requested < 1:
        raise ValueError("history must be at least 1")
    if history_requested > 199:
        raise ValueError("history must be <= 199 to match the project context budget")
    # A short output length cannot carry the requested context; keep the view
    # buildable and expose both requested and effective values in the audit.
    history = min(history_requested, length - 1)
    if seed < 0:
        raise ValueError("seed must be non-negative")

    requested_folds, fold_values = _normalise_folds(raw, folds)
    uid_values = pd.to_numeric(raw["uid"], errors="coerce")
    if uid_values.isna().any():
        raise ValueError("raw uid column contains missing/non-numeric values")
    if (uid_values % 1 != 0).any():
        raise ValueError("raw uid column must contain integers")
    uid_values = uid_values.astype(int)
    if not uid_values.is_unique:
        raise ValueError("raw uid values must be unique")

    selected = raw.loc[fold_values.isin(requested_folds)].copy()
    if selected.empty:
        raise ValueError(f"no rows found for requested folds {requested_folds}")
    selected_fold_values = fold_values.loc[selected.index]
    has_usetimes = "usetimes" in raw.columns

    sequences: List[_Sequence] = []
    for _, row in selected.iterrows():
        try:
            sequences.append(_parse_sequence(row, has_usetimes))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid raw row for uid={row.get('uid')!r}: {exc}") from exc

    rows: List[Dict[str, Any]] = []
    windows_audit: List[Dict[str, Any]] = []
    target_mapping: List[Dict[str, Any]] = []
    native_by_uid: Dict[int, List[int]] = {}
    selected_by_uid: Dict[int, List[int]] = {}
    candidate_count = 0
    dropped_tail_events = 0
    dropped_tail_sequences = 0
    boundary_target_block_size: Optional[int] = None

    for sequence in sequences:
        native_targets, dropped = _native_targets(sequence.n)
        native_by_uid[sequence.uid] = native_targets
        dropped_tail_events += int(dropped)
        if dropped:
            dropped_tail_sequences += 1

        if mode == "boundary":
            records, dropped_here, boundary_target_block_size = _boundary_records(
                sequence, length, history
            )
            if dropped_here != dropped:
                raise AssertionError("native tail accounting mismatch")
            selected_targets = native_targets
            candidate_count += len(native_targets)
        else:
            candidates = list(range(1, sequence.n))
            selected_targets = _select_targets(sequence.uid, candidates, seed)
            candidate_count += len(candidates)
            if mode == "multiscale":
                records = _multiscale_records(sequence, length, history, selected_targets)
            else:
                records = _related_records(sequence, length, history, selected_targets)
        selected_by_uid[sequence.uid] = [int(target) for target in selected_targets]

        for record in records:
            context_qidx = [int(qidx) for qidx in record["context_qidx"]]
            target_qidx = [int(qidx) for qidx in record["target_qidx"]]
            if not target_qidx:
                raise AssertionError("window must contain at least one target")
            if any(qidx <= 0 for qidx in target_qidx):
                raise AssertionError("target qidx must be positive")
            if context_qidx and max(context_qidx) >= min(target_qidx):
                raise AssertionError("history qidx must be strictly before target qidx")
            if context_qidx != sorted(context_qidx):
                raise AssertionError("history order must be preserved")
            if target_qidx != sorted(target_qidx):
                raise AssertionError("target order must be preserved")

            row, local_targets = _make_row(
                sequence, context_qidx, target_qidx, length, has_usetimes
            )
            window_index = len(rows)
            rows.append(row)
            window_audit: Dict[str, Any] = {
                "window": int(window_index),
                "uid": int(sequence.uid),
                "fold": int(sequence.fold),
                "source_start": int(context_qidx[0] if context_qidx else target_qidx[0]),
                "source_end": int(target_qidx[-1] + 1),
                "source_length": int(len(context_qidx) + len(target_qidx)),
                "context_qidx": context_qidx,
                "target_qidx": target_qidx,
                "target_local_positions": [int(position) for position in local_targets],
                "context_count": int(len(context_qidx)),
                "target_count": int(len(target_qidx)),
            }
            if mode == "boundary":
                window_audit["native_chunk_start"] = int(record["native_chunk_start"])
                window_audit["native_chunk_end"] = int(record["native_chunk_end"])
            if mode == "related":
                window_audit["related_context_rule"] = str(record["related_context_rule"])
            windows_audit.append(window_audit)
            for local_position, qidx in zip(local_targets, target_qidx):
                target_mapping.append(
                    {
                        "window": int(window_index),
                        "uid": int(sequence.uid),
                        "fold": int(sequence.fold),
                        "source_qidx": int(qidx),
                        "local_position": int(local_position),
                        "label": int(sequence.responses[qidx]),
                    }
                )

    output_columns = ["fold", "uid", "questions", "concepts", "responses", "timestamps"]
    if has_usetimes:
        output_columns.append("usetimes")
    output_columns.extend(["selectmasks", "source_qidx"])
    list_columns = ["questions", "concepts", "responses", "timestamps"]
    if has_usetimes:
        list_columns.append("usetimes")
    list_columns.extend(["selectmasks", "source_qidx"])
    windows_frame = pd.DataFrame(rows, columns=output_columns)

    native_pairs: Set[Tuple[int, int]] = {
        (uid, int(qidx)) for uid, qidxs in native_by_uid.items() for qidx in qidxs
    }
    selected_counts: Counter = Counter(
        (item["uid"], item["source_qidx"]) for item in target_mapping
    )
    selected_pairs: Set[Tuple[int, int]] = set(selected_counts)
    covered_native = native_pairs.intersection(selected_pairs)
    uncovered_native = native_pairs.difference(selected_pairs)
    selected_non_native = selected_pairs.difference(native_pairs)
    selected_target_count = len(target_mapping)
    unique_targets = len(selected_pairs)
    duplication_count = selected_target_count - unique_targets

    by_uid: Dict[str, Dict[str, Any]] = {}
    for sequence in sequences:
        native = [int(qidx) for qidx in native_by_uid[sequence.uid]]
        real_targets = list(range(1, sequence.n))
        selected_qidx = [int(qidx) for qidx in selected_by_uid.get(sequence.uid, [])]
        native_set = set(native)
        real_set = set(real_targets)
        selected_set = set(selected_qidx)
        by_uid[str(sequence.uid)] = {
            "fold": int(sequence.fold),
            "native_target_count": len(native),
            "real_target_count": len(real_targets),
            "selected_target_count": len(selected_qidx),
            "native_qidx": native,
            "real_target_qidx": real_targets,
            "selected_qidx": selected_qidx,
            "covered_native_qidx": sorted(native_set.intersection(selected_set)),
            "uncovered_native_qidx": sorted(native_set.difference(selected_set)),
            "unselected_real_qidx": sorted(real_set.difference(selected_set)),
            "selected_non_native_qidx": sorted(selected_set.difference(native_set)),
        }

    coverage_ratio = 1.0 if not native_pairs else len(covered_native) / len(native_pairs)
    context_event_count = sum(int(window["context_count"]) for window in windows_audit)
    target_event_count = sum(int(window["target_count"]) for window in windows_audit)
    output_folds = sorted(set(int(row["fold"]) for row in rows))
    uids_without_selected = [
        int(sequence.uid) for sequence in sequences if not selected_by_uid.get(sequence.uid)
    ]
    uids_without_native = [
        int(sequence.uid) for sequence in sequences if not native_by_uid[sequence.uid]
    ]
    uids_with_real_targets = [int(sequence.uid) for sequence in sequences if sequence.n >= 2]
    uids_with_real_targets_without_selection = [
        int(sequence.uid)
        for sequence in sequences
        if sequence.n >= 2 and not selected_by_uid.get(sequence.uid)
    ]

    all_lengths_equal = all(
        len(str(row[column]).split(",")) == length
        for row in rows
        for column in list_columns
    )
    selectmask_values_ok = all(
        set(str(row["selectmasks"]).split(",")).issubset({"1", str(PAD)}) for row in rows
    )
    selectmask_one_count = sum(
        str(row["selectmasks"]).split(",").count("1") for row in rows
    )
    pad_ok = True
    for window_audit, row in zip(windows_audit, rows):
        size = int(window_audit["source_length"])
        if size == length:
            continue
        for column in list_columns:
            tokens = str(row[column]).split(",")
            if any(token != str(PAD) for token in tokens[size:]):
                pad_ok = False
                break
        if not pad_ok:
            break
    first_event_never_target = all(
        not window_audit["target_local_positions"]
        or min(window_audit["target_local_positions"]) >= 1
        for window_audit in windows_audit
    )
    history_before_target = all(
        not window_audit["context_qidx"]
        or max(window_audit["context_qidx"]) < min(window_audit["target_qidx"])
        for window_audit in windows_audit
    )
    targets_positive = all(item["source_qidx"] > 0 for item in target_mapping)
    sequence_by_uid = {sequence.uid: sequence for sequence in sequences}
    labels_match_raw = all(
        item["label"]
        == int(sequence_by_uid[item["uid"]].responses[item["source_qidx"]])
        for item in target_mapping
    )

    audit: Dict[str, Any] = {
        "mode": mode,
        "folds": requested_folds,
        "length": length,
        "history": history,
        "history_requested": history_requested,
        "history_capped": history != history_requested,
        "seed": seed,
        "input_rows": int(len(selected)),
        "raw_input_rows": int(len(raw)),
        "input_sequences": int(len(sequences)),
        "output_rows": int(len(rows)),
        "selected_target_count": int(selected_target_count),
        "target_event_count": int(target_event_count),
        "context_event_count": int(context_event_count),
        "total_source_positions": int(target_event_count + context_event_count),
        "unique_targets": int(unique_targets),
        "duplication_count": int(duplication_count),
        "native_target_count": int(len(native_pairs)),
        "native_covered_target_count": int(len(covered_native)),
        "native_uncovered_target_count": int(len(uncovered_native)),
        "native_coverage_ratio": float(coverage_ratio),
        "selected_native_target_count": int(len(selected_pairs.intersection(native_pairs))),
        "selected_non_native_target_count": int(len(selected_non_native)),
        "candidate_target_count": int(candidate_count),
        "unselected_candidate_count": int(candidate_count - selected_target_count),
        "dropped_native_tail_events": int(dropped_tail_events),
        "dropped_native_tail_sequences": int(dropped_tail_sequences),
        "uids_without_selected_targets": uids_without_selected,
        "uids_without_native_targets": uids_without_native,
        "uids_with_real_targets": uids_with_real_targets,
        "uids_with_real_targets_without_selection": uids_with_real_targets_without_selection,
        "input_rows_by_fold": {
            str(fold): int((selected_fold_values == fold).sum()) for fold in requested_folds
        },
        "output_rows_by_fold": {
            str(fold): int((windows_frame["fold"] == fold).sum()) if len(windows_frame) else 0
            for fold in requested_folds
        },
        "selection": {
            "rule": "all_native_targets"
            if mode == "boundary"
            else "per_uid_seeded_max_targets",
            "seed": int(seed),
            "max_targets_per_uid": None
            if mode == "boundary"
            else int(MAX_MULTISCALE_TARGETS),
            "candidate_rule": "native_targets"
            if mode == "boundary"
            else "all_real_qidx_gt_0",
            "target_set_independent_of_history": mode in ("multiscale", "related"),
        },
        "mode_details": {
            "native_chunk_size": int(NATIVE_CHUNK),
            "native_min_tail": int(NATIVE_MIN_TAIL),
            "boundary_target_block_size": int(boundary_target_block_size)
            if boundary_target_block_size is not None
            else None,
            "boundary_full_block_context_capacity": int(length - boundary_target_block_size)
            if boundary_target_block_size is not None
            else None,
            "boundary_max_context_observed": int(
                max((window["context_count"] for window in windows_audit), default=0)
            )
            if mode == "boundary"
            else None,
            "loss_position": "all_selected_targets"
            if mode == "boundary"
            else "last_real_position",
            "history_meaning": "max_new_targets_per_window"
            if mode == "boundary"
            else "max_history_events",
            "related_context_rule": "kc_intersection_then_recent_real_event; "
            "recent_fallback_when_no_intersection"
            if mode == "related"
            else None,
        },
        "invariants": {
            "only_requested_folds": set(output_folds).issubset(set(requested_folds)),
            "fold0_used": 0 in output_folds,
            "all_fields_length_equal_length": bool(all_lengths_equal),
            "pad_value": int(PAD),
            "selectmask_values_only_1_or_minus1": bool(selectmask_values_ok),
            "selectmask_one_count_equals_selected_targets": bool(
                selectmask_one_count == selected_target_count
            ),
            "target_event_count_equals_selected_targets": bool(
                target_event_count == selected_target_count
            ),
            "padding_only_after_real_source": bool(pad_ok),
            "first_event_never_target": bool(first_event_never_target),
            "history_strictly_before_target": bool(history_before_target),
            "target_qidx_positive": bool(targets_positive),
            "labels_copied_from_raw": bool(labels_match_raw),
            "timestamps_copied_from_raw": True,
            "uid_not_concatenated": True,
            "native_target_set_equal": (
                selected_pairs == native_pairs if mode == "boundary" else None
            ),
            "duplication_count_zero": duplication_count == 0,
        },
        "target_coverage": {
            "native_target_count": int(len(native_pairs)),
            "native_covered_target_count": int(len(covered_native)),
            "native_uncovered_target_count": int(len(uncovered_native)),
            "native_coverage_ratio": float(coverage_ratio),
            "selected_target_count": int(selected_target_count),
            "target_event_count": int(target_event_count),
            "context_event_count": int(context_event_count),
            "total_source_positions": int(target_event_count + context_event_count),
            "unique_selected_targets": int(unique_targets),
            "selected_native_target_count": int(len(selected_pairs.intersection(native_pairs))),
            "selected_non_native_target_count": int(len(selected_non_native)),
            "candidate_target_count": int(candidate_count),
            "unselected_candidate_count": int(candidate_count - selected_target_count),
            "duplication_count": int(duplication_count),
            "uids_without_selected_targets": uids_without_selected,
            "uids_without_native_targets": uids_without_native,
            "uids_with_real_targets": uids_with_real_targets,
            "uids_with_real_targets_without_selection": uids_with_real_targets_without_selection,
            "by_uid": by_uid,
        },
        "windows": windows_audit,
        "target_mapping": target_mapping,
    }
    return windows_frame, audit
