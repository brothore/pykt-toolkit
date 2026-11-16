"""Self-contained CPU statistical student simulator for QIKT training views.

This module is deliberately dependency-light (numpy/pandas only).  It does not
import torch or pykt, does not train a model, and does not touch a GPU.

It consumes:

* ``raw``: the real complete ``train_valid_quelevel.csv`` frame, where every row
  is one student's full que-level sequence; and
* ``template``: an already-audited full-history view (the project's
  ``full199.csv`` in normal use).  Each row contains 200 comma-separated tokens
  in every sequence field: real prefix events, one target at the last real
  position, then ``-1`` padding.

It returns a derived frame in which every valid response has been re-sampled
from a simple Beta-Binomial ability/question-difficulty/persistence model, plus
a JSON-serialisable audit.  The output is *not* real student data.  The real
control (same template and weak UIDs, real labels retained) is intentionally
left to the caller.

Model
-----
Fitted only from folds 1-4 of ``raw``:

* question success rate with a Beta(2, 2) prior:
  ``(success_q + 2) / (total_q + 4)``;
* student success rate with the global training accuracy as prior mean and
  strength 10:
  ``(correct_u + 10 * global_rate) / (total_u + 10)``.

For one template window the starting ability is
``logit(smoothed_uid_rate) - logit(global_rate)``.  At every real position the
question logit is added, and for all but the first position a persistence term
``persistence * (2 * previous_simulated_response - 1)`` is added.  The
probability is ``sigmoid(...)``, clipped to ``[0.05, 0.95]``, and sampled in
causal order with
``numpy.random.default_rng(numpy.random.SeedSequence([seed, source_uid,
target_qidx]))``.  The current real answer is never used in its own
probability; only the previously *simulated* response enters the persistence
term.

Safety boundaries
-----------------
* Only folds 1-4 are parsed for statistics and template validation.
* Fold 0 rows are ignored and may not appear in the template or in
  ``weak_uids``.
* The emitted ``uid`` is synthetic: ``max_raw_uid + 1 + window_index``.
  The original student ID is preserved in ``source_uid``.
* The ``responses`` column is always regenerated; it is never copied from the
  template.
* No input frame is modified and no file is written by this module.
"""
from __future__ import annotations

from collections import Counter
import math
import operator
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

PAD = -1
TRAINING_FOLDS: Tuple[int, int, int, int] = (1, 2, 3, 4)

QUESTION_BETA_A = 2.0
QUESTION_BETA_B = 2.0
UID_PRIOR_STRENGTH = 10.0
PROBABILITY_CLIP_LOW = 0.05
PROBABILITY_CLIP_HIGH = 0.95
UNSEEN_QUESTION_PROBABILITY = 0.5

RAW_REQUIRED_COLUMNS = (
    "fold",
    "uid",
    "questions",
    "concepts",
    "responses",
    "timestamps",
)
TEMPLATE_REQUIRED_COLUMNS = RAW_REQUIRED_COLUMNS + ("selectmasks", "source_qidx")
TEMPLATE_SEQUENCE_COLUMNS = [
    "questions",
    "concepts",
    "responses",
    "timestamps",
    "selectmasks",
    "source_qidx",
]

LIMITATIONS = [
    "仅使用训练fold1-4的平滑统计量做概率模拟，不代表真实学生、真实学习过程或真实教学效果。",
    "合成responses由统计模型采样得到，不是真实标签；不得把合成正确率当作真实学生正确率。",
    "本模块不是生成式语言模型（LLM），不做语义生成，也不声称生成真实标签。",
    "学生能力只由UID平滑正确率表示，题目难度只由题目平滑正确率表示，持久性只使用一阶上一模拟反应。",
    "未见题目的题目概率回退到Beta(2,2)先验均值0.5；概率在采样前裁剪到[0.05,0.95]。",
    "合成UID只存在于派生DataFrame/CSV中，绝不写回真实数据；真实对照需调用方用同模板保留真实标签构建。",
]


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if value.empty:
        raise ValueError(f"{name} must not be empty")
    missing = [column for column in name_required_columns(name) if column not in value.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    return value


def name_required_columns(name: str) -> Tuple[str, ...]:
    if name == "raw":
        return RAW_REQUIRED_COLUMNS
    if name == "template":
        return TEMPLATE_REQUIRED_COLUMNS
    raise ValueError(f"unknown frame name {name!r}")


def _integer_column(frame: pd.DataFrame, column: str, name: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} column {column!r} contains missing/non-numeric values")
    if (values % 1 != 0).any():
        raise ValueError(f"{name} column {column!r} must contain integers")
    return values.astype(int)


def _as_token_list(value: Any, field: str, context: str) -> List[str]:
    if value is None:
        raise ValueError(f"{context}: field {field!r} is missing")
    if isinstance(value, (list, tuple, np.ndarray)):
        raw_tokens = list(value)
    else:
        try:
            is_missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            is_missing = False
        if is_missing:
            raise ValueError(f"{context}: field {field!r} is missing")
        raw_tokens = str(value).split(",")
    tokens = [str(token).strip() for token in raw_tokens]
    if not tokens:
        raise ValueError(f"{context}: field {field!r} is empty")
    if any(token == "" for token in tokens):
        raise ValueError(f"{context}: field {field!r} contains an empty token")
    return tokens


def _int_tokens(tokens: Sequence[str], field: str, context: str) -> List[int]:
    try:
        return [int(token) for token in tokens]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: field {field!r} is not an integer list") from exc


def _logit(probability: float) -> float:
    # The clip only protects logit(0)/logit(1); probabilities are clipped to
    # [0.05, 0.95] before sampling as required.
    probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _validate_raw(raw: pd.DataFrame) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, int], int]:
    """Parse only the training folds; return records, uid->fold, max training uid."""
    fold_values = _integer_column(raw, "fold", "raw")
    uid_values = _integer_column(raw, "uid", "raw")
    if (uid_values < 0).any():
        raise ValueError("raw uid values must be non-negative")
    if uid_values.duplicated().any():
        duplicates = sorted(int(uid) for uid in uid_values[uid_values.duplicated()].unique())
        raise ValueError(f"raw uid values must be unique; duplicates: {duplicates}")

    uid_to_fold = {int(uid): int(fold) for uid, fold in zip(uid_values, fold_values)}
    training_mask = fold_values.isin(TRAINING_FOLDS)
    if not training_mask.any():
        raise ValueError("raw contains no rows in training folds 1-4")

    has_usetimes = "usetimes" in raw.columns
    training: Dict[int, Dict[str, Any]] = {}
    for record in raw.loc[training_mask].to_dict("records"):
        uid = int(record["uid"])
        context = f"raw uid={uid}"
        questions = _int_tokens(
            _as_token_list(record["questions"], "questions", context), "questions", context
        )
        concept_tokens = _as_token_list(record["concepts"], "concepts", context)
        responses = _int_tokens(
            _as_token_list(record["responses"], "responses", context), "responses", context
        )
        timestamps = _int_tokens(
            _as_token_list(record["timestamps"], "timestamps", context), "timestamps", context
        )
        usetimes: Optional[List[int]] = None
        if has_usetimes:
            usetimes = _int_tokens(
                _as_token_list(record["usetimes"], "usetimes", context), "usetimes", context
            )

        lengths = {
            "questions": len(questions),
            "concepts": len(concept_tokens),
            "responses": len(responses),
            "timestamps": len(timestamps),
        }
        if usetimes is not None:
            lengths["usetimes"] = len(usetimes)
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{context}: inconsistent field lengths {lengths}")
        if not questions:
            raise ValueError(f"{context}: empty sequence")
        if any(question < 0 for question in questions):
            raise ValueError(f"{context}: questions must be non-negative")
        if any(concept in ("", "-1") for concept in concept_tokens):
            raise ValueError(f"{context}: concepts contain an empty/padding token")
        if any(response not in (0, 1) for response in responses):
            raise ValueError(f"{context}: responses must be 0/1")
        if any(timestamp < 0 for timestamp in timestamps):
            raise ValueError(f"{context}: timestamps must be non-negative")
        if usetimes is not None and any(usetime < 0 for usetime in usetimes):
            raise ValueError(f"{context}: usetimes must be non-negative")

        training[uid] = {
            "fold": int(record["fold"]),
            "questions": questions,
            "concept_tokens": concept_tokens,
            "responses": responses,
            "timestamps": timestamps,
            "usetimes": usetimes,
        }

    return training, uid_to_fold, max(training)


def _normalise_weak_uids(
    weak_uids: Sequence[int], uid_to_fold: Dict[int, int]
) -> Tuple[Set[int], List[int]]:
    if isinstance(weak_uids, (str, bytes)):
        raise TypeError("weak_uids must be a sequence of integers, not a string")
    try:
        values = list(weak_uids)
    except TypeError as exc:
        raise TypeError("weak_uids must be an iterable of integers") from exc
    if not values:
        raise ValueError("weak_uids must not be empty")

    normalised: List[int] = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError("weak_uids must contain integers, not booleans")
        try:
            uid = operator.index(value)
        except TypeError as exc:
            raise TypeError(f"weak_uids contains a non-integer value: {value!r}") from exc
        if uid < 0:
            raise ValueError("weak_uids must be non-negative")
        normalised.append(int(uid))

    weak_set = set(normalised)
    fold0 = sorted(uid for uid in weak_set if uid_to_fold.get(uid) == 0)
    if fold0:
        raise ValueError(f"weak_uids must not contain fold0 validation uids: {fold0}")
    unknown = sorted(uid for uid in weak_set if uid not in uid_to_fold)
    if unknown:
        raise ValueError(f"weak_uids are not present in raw: {unknown}")
    not_training = sorted(
        uid for uid in weak_set if uid_to_fold[uid] not in TRAINING_FOLDS
    )
    if not_training:
        raise ValueError(f"weak_uids must belong to training folds 1-4: {not_training}")
    return weak_set, sorted(weak_set)


def _validate_template_folds(template: pd.DataFrame) -> Set[int]:
    template_fold = _integer_column(template, "fold", "template")
    template_uid = _integer_column(template, "uid", "template")
    if (template_uid < 0).any():
        raise ValueError("template uid values must be non-negative")

    bad_folds = sorted(
        {int(fold) for fold in template_fold.unique() if int(fold) not in TRAINING_FOLDS}
    )
    if bad_folds:
        raise ValueError(
            "template must only contain folds 1-4 (fold0 is the validation fold); "
            f"found folds {bad_folds}"
        )
    return {int(uid) for uid in template_uid.unique()}


def _prepare_template_row(
    row: Dict[str, Any],
    raw_training: Dict[int, Dict[str, Any]],
    uid_to_fold: Dict[int, int],
    template_has_usetimes: bool,
) -> Dict[str, Any]:
    uid = int(row["uid"])
    fold = int(row["fold"])
    context = f"template uid={uid} fold={fold}"
    if uid not in raw_training:
        raise ValueError(f"{context}: uid is not present in raw training folds")
    if uid_to_fold.get(uid) != fold:
        raise ValueError(
            f"{context}: fold does not match raw fold {uid_to_fold.get(uid)!r}"
        )

    fields = list(TEMPLATE_SEQUENCE_COLUMNS)
    if template_has_usetimes:
        fields.insert(4, "usetimes")
    tokens = {
        field: _as_token_list(row[field], field, context)
        for field in fields
    }
    lengths = {field: len(values) for field, values in tokens.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{context}: inconsistent field lengths {lengths}")
    length = lengths["questions"]
    if length < 2:
        raise ValueError(f"{context}: sequence length must be at least 2")

    source_values = _int_tokens(tokens["source_qidx"], "source_qidx", context)
    mask_values = _int_tokens(tokens["selectmasks"], "selectmasks", context)

    # Padding is defined by source_qidx and must be a single trailing block in
    # every sequence field.
    first_pad = length
    for position, value in enumerate(source_values):
        if value == PAD:
            first_pad = position
            break
    n_real = first_pad
    if n_real < 2:
        raise ValueError(f"{context}: at least one real context event and one target are required")
    if any(value != PAD for value in source_values[n_real:]):
        raise ValueError(f"{context}: source_qidx has a real value after padding")
    if any(value < 0 for value in source_values[:n_real]):
        raise ValueError(f"{context}: source_qidx contains a negative real value")
    if any(
        source_values[position] >= source_values[position + 1]
        for position in range(n_real - 1)
    ):
        raise ValueError(f"{context}: history/source_qidx must be strictly increasing")

    for field in fields:
        values = tokens[field]
        if any(value != str(PAD) for value in values[n_real:]):
            raise ValueError(f"{context}: field {field!r} is not padded with -1 after the real prefix")
        if field == "selectmasks":
            continue
        if any(value == str(PAD) for value in values[:n_real]):
            raise ValueError(f"{context}: field {field!r} contains -1 inside the real prefix")

    if any(value not in (1, PAD) for value in mask_values):
        raise ValueError(f"{context}: selectmasks may only contain 1 and -1")
    targets = [position for position, value in enumerate(mask_values) if value == 1]
    if len(targets) != 1:
        raise ValueError(f"{context}: exactly one selectmask=1 target is required")
    target_position = targets[0]
    if target_position >= n_real:
        raise ValueError(f"{context}: target selectmask falls in padding")
    if target_position == 0:
        raise ValueError(f"{context}: target must not be the first real position")
    if target_position != n_real - 1:
        raise ValueError(f"{context}: target must be the last real position (last question before padding)")
    if any(mask_values[position] != PAD for position in range(target_position)):
        raise ValueError(f"{context}: context selectmasks must be -1")
    if any(mask_values[position] != PAD for position in range(n_real, length)):
        raise ValueError(f"{context}: padding selectmasks must be -1")

    target_qidx = int(source_values[target_position])
    if target_qidx <= 0:
        raise ValueError(f"{context}: target_qidx must be positive")

    question_values = _int_tokens(tokens["questions"], "questions", context)
    response_values = _int_tokens(tokens["responses"], "responses", context)
    timestamp_values = _int_tokens(tokens["timestamps"], "timestamps", context)
    usetimes_values = (
        _int_tokens(tokens["usetimes"], "usetimes", context)
        if template_has_usetimes
        else None
    )

    raw_record = raw_training[uid]
    raw_questions = raw_record["questions"]
    raw_concepts = raw_record["concept_tokens"]
    raw_responses = raw_record["responses"]
    raw_timestamps = raw_record["timestamps"]
    raw_usetimes = raw_record["usetimes"]

    if source_values[target_position] >= len(raw_questions):
        raise ValueError(f"{context}: target_qidx exceeds raw sequence length")
    for position, qidx in enumerate(source_values[:n_real]):
        if qidx < 0 or qidx >= len(raw_questions):
            raise ValueError(f"{context}: source_qidx {qidx} exceeds raw sequence length")
        if question_values[position] != raw_questions[qidx]:
            raise ValueError(
                f"{context}: question at source_qidx={qidx} does not match raw "
                f"({question_values[position]} != {raw_questions[qidx]})"
            )
        if tokens["concepts"][position] != raw_concepts[qidx]:
            raise ValueError(
                f"{context}: concept at source_qidx={qidx} does not match raw"
            )
        if timestamp_values[position] != raw_timestamps[qidx]:
            raise ValueError(
                f"{context}: timestamp at source_qidx={qidx} does not match raw"
            )
        if response_values[position] != raw_responses[qidx]:
            raise ValueError(
                f"{context}: real response at source_qidx={qidx} does not match raw"
            )
        if template_has_usetimes:
            if raw_usetimes is None:
                raise ValueError(f"{context}: template has usetimes but raw does not")
            if usetimes_values is not None and usetimes_values[position] != raw_usetimes[qidx]:
                raise ValueError(
                    f"{context}: usetime at source_qidx={qidx} does not match raw"
                )

    return {
        "uid": uid,
        "fold": fold,
        "length": length,
        "n_real": n_real,
        "target_position": target_position,
        "target_qidx": target_qidx,
        "source_values": source_values[:n_real],
        "question_values": question_values[:n_real],
        "response_values": response_values[:n_real],
        "tokens": tokens,
        "real_target_response": int(response_values[target_position]),
    }


def _simulate_responses(
    *,
    source_uid: int,
    target_qidx: int,
    seed: int,
    persistence: float,
    ability: float,
    question_probabilities: Dict[int, float],
    questions: Sequence[int],
    target_position: int,
) -> Tuple[List[int], float]:
    """Sample one window in causal order and return responses + target probability."""
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(source_uid), int(target_qidx)])
    )
    simulated: List[int] = []
    target_probability: Optional[float] = None
    for position, question in enumerate(questions):
        question_logit = _logit(
            question_probabilities.get(int(question), UNSEEN_QUESTION_PROBABILITY)
        )
        persistence_term = 0.0
        if position > 0:
            persistence_term = float(persistence) * (2 * simulated[-1] - 1)
        probability = _sigmoid(ability + question_logit + persistence_term)
        probability = min(max(probability, PROBABILITY_CLIP_LOW), PROBABILITY_CLIP_HIGH)
        if position == target_position:
            target_probability = float(probability)
        simulated.append(1 if rng.random() < probability else 0)

    if target_probability is None:
        raise AssertionError("target probability was not computed")
    return simulated, target_probability


def _switch_counts(responses: Sequence[int]) -> Tuple[int, int]:
    if len(responses) < 2:
        return 0, 0
    switches = sum(
        1 for previous, current in zip(responses, responses[1:]) if previous != current
    )
    return int(switches), int(len(responses) - 1)


def simulate_training_views(
    raw: pd.DataFrame,
    template: pd.DataFrame,
    weak_uids: Sequence[int],
    seed: int = 42,
    persistence: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create simulated training views for weak training students.

    Parameters
    ----------
    raw:
        Real complete que-level frame.  Only folds 1-4 are parsed for fitting
        and for template-content checks.
    template:
        Audited full-history template (normally ``full199.csv``).  Every
        sequence field must have the same number of comma-separated tokens,
        with one target at the last real position and ``-1`` padding.
    weak_uids:
        Non-empty sequence of training UIDs (folds 1-4) whose template windows
        should be emitted.  Fold 0 UIDs and unknown UIDs are rejected.
    seed:
        Non-negative root seed for the per-window RNG.
    persistence:
        Strength of the previous-simulated-response term, in ``[0, 1]``.

    Returns
    -------
    frame, audit:
        ``frame`` is a derived CSV-ready frame.  ``audit`` is JSON-serialisable
        and contains per-row synthetic/source UID, target, real and simulated
        target response, target probability, fit statistics, accuracy,
        reaction-switch statistics, question coverage, and explicit flags.
    """
    raw = _require_dataframe(raw, "raw")
    template = _require_dataframe(template, "template")

    if isinstance(seed, bool):
        raise TypeError("seed must be a non-negative integer")
    try:
        seed = int(operator.index(seed))
    except TypeError as exc:
        raise TypeError("seed must be a non-negative integer") from exc
    if seed < 0:
        raise ValueError("seed must be non-negative")

    try:
        persistence = float(persistence)
    except (TypeError, ValueError) as exc:
        raise TypeError("persistence must be a finite number in [0, 1]") from exc
    if not math.isfinite(persistence) or not (0.0 <= persistence <= 1.0):
        raise ValueError("persistence must be a finite number in [0, 1]")

    raw_training, uid_to_fold, max_training_uid = _validate_raw(raw)
    weak_set, _ = _normalise_weak_uids(weak_uids, uid_to_fold)

    template_has_usetimes = "usetimes" in template.columns
    if template_has_usetimes and "usetimes" not in raw.columns:
        raise ValueError("template has usetimes but raw does not")

    # Validate the whole audited template, not only the weak-UID subset, so a
    # fold0 leak or a content mismatch cannot hide in an unselected row.
    template_uids = _validate_template_folds(template)
    prepared_rows: List[Dict[str, Any]] = []
    expected_length: Optional[int] = None
    for row in template.to_dict("records"):
        prepared = _prepare_template_row(
            row, raw_training, uid_to_fold, template_has_usetimes
        )
        length = int(prepared["length"])
        if expected_length is None:
            expected_length = length
        elif length != expected_length:
            raise ValueError(
                "template rows have inconsistent sequence lengths: "
                f"{expected_length} and {length}"
            )
        if int(prepared["uid"]) in weak_set:
            prepared_rows.append(prepared)
    if not prepared_rows:
        raise ValueError("no template rows found for weak_uids")
    if expected_length is None:
        raise ValueError("template contains no rows")

    # Fit only from training folds.  Counter keys/values are plain Python ints.
    question_total: Counter[int] = Counter()
    question_correct: Counter[int] = Counter()
    uid_total: Counter[int] = Counter()
    uid_correct: Counter[int] = Counter()
    global_total = 0
    global_correct = 0
    for uid, record in raw_training.items():
        for question, response in zip(record["questions"], record["responses"]):
            question_total[int(question)] += 1
            question_correct[int(question)] += int(response)
            uid_total[uid] += 1
            uid_correct[uid] += int(response)
            global_total += 1
            global_correct += int(response)

    if global_total == 0:
        raise ValueError("raw training folds contain no responses")
    global_rate = float(global_correct) / float(global_total)
    question_probabilities = {
        int(question): float(question_correct[question] + QUESTION_BETA_A)
        / float(question_total[question] + QUESTION_BETA_A + QUESTION_BETA_B)
        for question in question_total
    }
    uid_probabilities = {
        int(uid): float(uid_correct[uid] + UID_PRIOR_STRENGTH * global_rate)
        / float(uid_total[uid] + UID_PRIOR_STRENGTH)
        for uid in uid_total
    }

    # Held-out identifiers are used only to reserve a disjoint namespace;
    # their labels, items and timestamps do not enter fitting or generation.
    synthetic_uid_start = max(uid_to_fold) + 1
    rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    selected_real_correct = 0
    selected_synthetic_correct = 0
    selected_agreement = 0
    valid_response_count = 0
    adjacent_pairs = 0
    real_switches = 0
    synthetic_switches = 0
    selected_questions: Set[int] = set()
    target_questions: Set[int] = set()

    for window_index, prepared in enumerate(prepared_rows):
        length = int(prepared["length"])
        source_uid = int(prepared["uid"])
        target_qidx = int(prepared["target_qidx"])
        n_real = int(prepared["n_real"])
        target_position = int(prepared["target_position"])
        questions = prepared["question_values"]
        real_responses = prepared["response_values"]
        ability = _logit(uid_probabilities[source_uid]) - _logit(global_rate)

        simulated_responses, target_probability = _simulate_responses(
            source_uid=source_uid,
            target_qidx=target_qidx,
            seed=seed,
            persistence=persistence,
            ability=ability,
            question_probabilities=question_probabilities,
            questions=questions,
            target_position=target_position,
        )

        synthetic_uid = synthetic_uid_start + window_index
        tokens = prepared["tokens"]
        response_tokens = [str(value) for value in simulated_responses]
        response_tokens.extend([str(PAD)] * (length - n_real))
        output_row: Dict[str, Any] = {
            "fold": int(prepared["fold"]),
            "uid": int(synthetic_uid),
            "questions": ",".join(tokens["questions"]),
            "concepts": ",".join(tokens["concepts"]),
            "responses": ",".join(response_tokens),
            "timestamps": ",".join(tokens["timestamps"]),
            "selectmasks": ",".join(tokens["selectmasks"]),
            "source_qidx": ",".join(tokens["source_qidx"]),
            "source_uid": source_uid,
            "is_synthetic": 1,
        }
        if template_has_usetimes:
            output_row["usetimes"] = ",".join(tokens["usetimes"])
        rows.append(output_row)

        real_target = int(prepared["real_target_response"])
        simulated_target = int(simulated_responses[target_position])
        audit_rows.append(
            {
                "synthetic_uid": int(synthetic_uid),
                "source_uid": source_uid,
                "fold": int(prepared["fold"]),
                "target_qidx": target_qidx,
                "target_local_position": target_position,
                "real_response": real_target,
                "simulated_response": simulated_target,
                "predicted_target_probability": float(target_probability),
                "valid_response_count": n_real,
            }
        )

        selected_real_correct += int(sum(real_responses))
        selected_synthetic_correct += int(sum(simulated_responses))
        selected_agreement += int(
            sum(1 for real, simulated in zip(real_responses, simulated_responses) if real == simulated)
        )
        valid_response_count += n_real
        real_window_switches, window_pairs = _switch_counts(real_responses)
        synthetic_window_switches, _ = _switch_counts(simulated_responses)
        real_switches += real_window_switches
        synthetic_switches += synthetic_window_switches
        adjacent_pairs += window_pairs
        selected_questions.update(int(question) for question in questions)
        target_questions.add(int(questions[target_position]))

    if expected_length is None:
        raise AssertionError("no selected template rows were processed")

    synthetic_uids = {int(row["uid"]) for row in rows}
    if synthetic_uids.intersection(raw_training):
        raise AssertionError("synthetic uid collides with a training uid")

    training_questions: Set[int] = set(question_total)
    unseen_window_questions = sorted(selected_questions - training_questions)
    unseen_target_questions = sorted(target_questions - training_questions)
    weak_without_template = sorted(weak_set - template_uids)

    real_target_correct = sum(int(row["real_response"]) for row in audit_rows)
    synthetic_target_correct = sum(int(row["simulated_response"]) for row in audit_rows)
    target_agreement = sum(
        1 for row in audit_rows if int(row["real_response"]) == int(row["simulated_response"])
    )
    target_count = len(audit_rows)
    real_target_accuracy = (
        float(real_target_correct) / float(target_count) if target_count else 0.0
    )
    synthetic_target_accuracy = (
        float(synthetic_target_correct) / float(target_count) if target_count else 0.0
    )
    target_agreement_rate = (
        float(target_agreement) / float(target_count) if target_count else 0.0
    )
    real_valid_accuracy = (
        float(selected_real_correct) / float(valid_response_count)
        if valid_response_count
        else 0.0
    )
    synthetic_valid_accuracy = (
        float(selected_synthetic_correct) / float(valid_response_count)
        if valid_response_count
        else 0.0
    )
    valid_agreement_rate = (
        float(selected_agreement) / float(valid_response_count)
        if valid_response_count
        else 0.0
    )
    reaction_switch_rate_real = (
        float(real_switches) / float(adjacent_pairs) if adjacent_pairs else 0.0
    )
    reaction_switch_rate_synthetic = (
        float(synthetic_switches) / float(adjacent_pairs) if adjacent_pairs else 0.0
    )
    label_switch_rate = 1.0 - valid_agreement_rate if valid_response_count else 0.0

    frame_columns = [
        "fold",
        "uid",
        "questions",
        "concepts",
        "responses",
        "timestamps",
    ]
    if template_has_usetimes:
        frame_columns.append("usetimes")
    frame_columns.extend(["selectmasks", "source_qidx", "source_uid", "is_synthetic"])
    frame = pd.DataFrame(rows, columns=frame_columns)

    audit: Dict[str, Any] = {
        "method": "beta_binomial_uid_ability_question_difficulty_persistence",
        "fit_folds": list(TRAINING_FOLDS),
        "fit_folds_present": sorted(
            {int(record["fold"]) for record in raw_training.values()}
        ),
        "raw_input_rows": int(len(raw)),
        "raw_training_rows": int(len(raw_training)),
        "training_uid_count": int(len(raw_training)),
        "template_input_rows": int(len(template)),
        "template_selected_rows": int(len(prepared_rows)),
        "weak_uid_count": int(len(weak_set)),
        "weak_uids_without_template": weak_without_template,
        "synthetic_rows": int(len(rows)),
        "selected_target_count": int(len(rows)),
        "real_valid_responses": int(valid_response_count),
        "simulated_valid_responses": int(valid_response_count),
        "parameters": {
            "seed": int(seed),
            "persistence": float(persistence),
            "fit_folds": list(TRAINING_FOLDS),
            "question_beta_prior_a": float(QUESTION_BETA_A),
            "question_beta_prior_b": float(QUESTION_BETA_B),
            "uid_prior_strength": float(UID_PRIOR_STRENGTH),
            "uid_prior_mean": float(global_rate),
            "global_training_accuracy": float(global_rate),
            "unseen_question_probability": float(UNSEEN_QUESTION_PROBABILITY),
            "probability_clip_low": float(PROBABILITY_CLIP_LOW),
            "probability_clip_high": float(PROBABILITY_CLIP_HIGH),
            "sequence_length": int(expected_length),
            "template_has_usetimes": bool(template_has_usetimes),
            "synthetic_uid_rule": "max_raw_uid+1+window_index",
            "synthetic_uid_start": int(synthetic_uid_start),
            "rng": "numpy.random.default_rng(numpy.random.SeedSequence([seed, source_uid, target_qidx]))",
            "sampling": "sequential_causal_previous_simulated_response_only",
        },
        "accuracy": {
            "target_count": int(target_count),
            "real_target_correct": int(real_target_correct),
            "synthetic_target_correct": int(synthetic_target_correct),
            "real_target_accuracy": float(real_target_accuracy),
            "synthetic_target_accuracy": float(synthetic_target_accuracy),
            "target_agreement_count": int(target_agreement),
            "target_agreement_rate": float(target_agreement_rate),
            "valid_response_count": int(valid_response_count),
            "real_valid_response_accuracy": float(real_valid_accuracy),
            "synthetic_valid_response_accuracy": float(synthetic_valid_accuracy),
            "valid_response_agreement_rate": float(valid_agreement_rate),
        },
        "real_target_accuracy": float(real_target_accuracy),
        "synthetic_target_accuracy": float(synthetic_target_accuracy),
        "reaction_switch_rate_real": float(reaction_switch_rate_real),
        "reaction_switch_rate_synthetic": float(reaction_switch_rate_synthetic),
        "reaction_switch_rate_definition": (
            "fraction of adjacent real events within a window whose response changes; "
            "padding is ignored"
        ),
        "adjacent_pairs": int(adjacent_pairs),
        "real_reaction_switch_count": int(real_switches),
        "synthetic_reaction_switch_count": int(synthetic_switches),
        "label_switch_rate": float(label_switch_rate),
        "question_coverage": {
            "training_unique_questions": int(len(training_questions)),
            "selected_window_unique_questions": int(len(selected_questions)),
            "selected_target_unique_questions": int(len(target_questions)),
            "window_question_coverage_ratio": (
                float(len(selected_questions.intersection(training_questions)))
                / float(len(training_questions))
                if training_questions
                else 0.0
            ),
            "target_question_coverage_ratio": (
                float(len(target_questions.intersection(training_questions)))
                / float(len(training_questions))
                if training_questions
                else 0.0
            ),
            "unseen_window_questions": unseen_window_questions,
            "unseen_target_questions": unseen_target_questions,
            "all_selected_questions_seen_in_fit": not unseen_window_questions,
        },
        "fold0_used": False,
        "labels_are_synthetic": True,
        "limitations": list(LIMITATIONS),
        "invariants": {
            "only_training_folds_in_template": True,
            "template_fold0_used": False,
            "exactly_one_target_per_row": True,
            "target_not_first_valid_position": True,
            "history_strictly_before_target": True,
            "all_sequence_fields_preserve_template_length": True,
            "padding_preserved": True,
            "questions_concepts_timestamps_source_qidx_masks_copied": True,
            "responses_regenerated": True,
            "synthetic_uids_disjoint_from_training_uids": True,
            "synthetic_uids_disjoint_from_all_real_uids": True,
            "raw_inputs_not_modified": True,
        },
        "rows": audit_rows,
    }

    return frame, audit
