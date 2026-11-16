"""Post-hoc sequence features and explanatory groups.

The functions in this module use only NumPy/pandas and the standard library.
They never read predictions or labels for routing, and every frequency or
quantile threshold is learned from the declared training folds only.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd


FEATURE_COLUMNS = (
    "question_targets",
    "correctness_posthoc",
    "switch_rate_posthoc",
    "rare_question_fraction",
    "distinct_kcs",
    "mean_prefix_kc_support",
    "mean_log_gap",
    "large_gap_fraction",
    "multikc_fraction",
)

_RAW_COLUMNS = ("uid", "fold", "questions", "concepts", "responses")
_THRESHOLD_FEATURES = (
    "rare_question_fraction",
    "mean_log_gap",
    "large_gap_fraction",
    "mean_prefix_kc_support",
    "distinct_kcs",
    "multikc_fraction",
)
_GROUP_ORDER = (
    "全部主序列",
    "固定baseline弱10%",
    "固定baseline弱20%",
    "固定baseline弱25%",
    "固定baseline强25%",
    "短序列<100题",
    "长序列≥400题",
    "低正确率<.4（事后）",
    "高切换≥.5（事后）",
    "低频题比例>训练Q75",
    "时间间隔≥训练Q75",
    "长中断比例>训练Q75",
    "相关历史覆盖≥训练Q75",
    "KC种类≥训练Q75",
    "多KC比例≥训练Q75",
)
_GROUP_ALIASES = {
    "all": "全部主序列",
    "fixed_baseline_weak10": "固定baseline弱10%",
    "weak10": "固定baseline弱10%",
    "fixed_baseline_weak20": "固定baseline弱20%",
    "weak20": "固定baseline弱20%",
    "fixed_baseline_weak25": "固定baseline弱25%",
    "weak25": "固定baseline弱25%",
    "fixed_baseline_strong25": "固定baseline强25%",
    "strong25": "固定baseline强25%",
    "short_lt100": "短序列<100题",
    "short": "短序列<100题",
    "long_ge400": "长序列≥400题",
    "long": "长序列≥400题",
    "low_correctness_posthoc_lt0.4": "低正确率<.4（事后）",
    "low_correctness": "低正确率<.4（事后）",
    "high_switch_posthoc_ge0.5": "高切换≥.5（事后）",
    "high_switch": "高切换≥.5（事后）",
    "rare_question_fraction_gt_train_q75": "低频题比例>训练Q75",
    "rare_heavy": "低频题比例>训练Q75",
    "mean_log_gap_ge_train_q75": "时间间隔≥训练Q75",
    "time_gap": "时间间隔≥训练Q75",
    "large_gap_fraction_gt_train_q75": "长中断比例>训练Q75",
    "large_gap": "长中断比例>训练Q75",
    "mean_prefix_kc_support_ge_train_q75": "相关历史覆盖≥训练Q75",
    "history_support": "相关历史覆盖≥训练Q75",
    "distinct_kcs_ge_train_q75": "KC种类≥训练Q75",
    "many_kcs": "KC种类≥训练Q75",
    "multikc_fraction_ge_train_q75": "多KC比例≥训练Q75",
    "high_multikc": "多KC比例≥训练Q75",
}


class _GroupMasks(dict):
    """A mapping that also accepts short English aliases for group names."""

    def __getitem__(self, key):
        try:
            return super().__getitem__(key)
        except KeyError:
            canonical = _GROUP_ALIASES.get(key)
            if canonical is None:
                raise
            return super().__getitem__(canonical)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return super().__contains__(key) or key in _GROUP_ALIASES


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null", "<na>"}:
            return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _uid_text(value):
    if value is None:
        raise ValueError("uid must not be missing")
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        raise ValueError("uid must not be missing")
    if isinstance(value, (bool, np.bool_)):
        text = str(bool(value))
    elif isinstance(value, (int, np.integer)):
        text = str(int(value))
    elif isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("uid must be finite")
        text = str(int(number)) if number.is_integer() else repr(number)
    else:
        text = str(value).strip()
    if not text:
        raise ValueError("uid must be nonempty")
    return text


def _id_text(value):
    """Canonicalise question/KC identifiers without assuming numeric data."""
    if _is_missing(value):
        raise ValueError("question/concept identifier must not be missing")
    text = str(value).strip()
    if not text:
        raise ValueError("question/concept identifier must be nonempty")
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isfinite(number) and number.is_integer() and abs(number) < 1e15:
        return str(int(number))
    return text


def _tokens(value, field, uid):
    if _is_missing(value):
        raise ValueError(f"{uid}: {field} must not be missing")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{uid}: {field} must not be empty")
        items = text.split(",")
    elif isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        items = list(value)
    else:
        items = [value]
    output = []
    for item in items:
        if _is_missing(item):
            raise ValueError(f"{uid}: {field} contains a missing entry")
        text = str(item).strip()
        if not text:
            raise ValueError(f"{uid}: {field} contains an empty entry")
        output.append(text)
    return output


def _parse_labels(value, uid):
    tokens = _tokens(value, "responses", uid)
    labels = []
    for token in tokens:
        try:
            number = float(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{uid}: response labels must be numeric") from exc
        if not math.isfinite(number) or number not in (0.0, 1.0):
            raise ValueError(f"{uid}: responses must contain only 0/1 labels")
        labels.append(int(number))
    return np.asarray(labels, dtype=np.int64)


def _parse_timestamps(value, length, uid):
    """Return a validated timestamp array, or ``None`` when data are missing.

    Missing timestamps are never imputed.  A present timestamp array must have
    exactly one value per question, be finite/non-negative, and be
    non-decreasing.  ``None`` makes both time-derived features ``NaN``.
    """
    if _is_missing(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        items = text.split(",")
    elif isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        items = list(value)
    else:
        items = [value]
    if not items:
        return None
    if len(items) != length:
        raise ValueError(f"{uid}: timestamps length {len(items)} differs from sequence length {length}")
    if any(_is_missing(item) or (isinstance(item, str) and not item.strip()) for item in items):
        return None
    values = []
    for item in items:
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{uid}: timestamps must be numeric or missing") from exc
        if not math.isfinite(number):
            raise ValueError(f"{uid}: timestamps must be finite or missing")
        if number < 0:
            raise ValueError(f"{uid}: timestamps must be non-negative")
        values.append(number)
    array = np.asarray(values, dtype=float)
    if np.any(np.diff(array) < 0):
        raise ValueError(f"{uid}: timestamps must be non-decreasing")
    return array


def _parse_row(row, uid):
    questions = [_id_text(item) for item in _tokens(row["questions"], "questions", uid)]
    raw_concepts = row["concepts"]
    if isinstance(raw_concepts, (list, tuple, np.ndarray, pd.Series)):
        raw_concepts = list(raw_concepts)
        concept_tokens = [
            "_".join(str(part) for part in item)
            if isinstance(item, (list, tuple, np.ndarray, pd.Series))
            else str(item)
            for item in raw_concepts
        ]
    else:
        concept_tokens = _tokens(raw_concepts, "concepts", uid)
    concepts = []
    for token in concept_tokens:
        parts = [_id_text(part) for part in token.split("_")]
        if not parts:
            raise ValueError(f"{uid}: concepts contains an empty question entry")
        concepts.append(parts)
    labels = _parse_labels(row["responses"], uid)
    if not questions:
        raise ValueError(f"{uid}: a sequence must contain at least one question")
    if len(concepts) != len(questions):
        raise ValueError(f"{uid}: concepts length {len(concepts)} differs from questions length {len(questions)}")
    if len(labels) != len(questions):
        raise ValueError(f"{uid}: responses length {len(labels)} differs from questions length {len(questions)}")
    timestamps = _parse_timestamps(row["timestamps"], len(questions), uid)
    return questions, concepts, labels, timestamps


def _feature_row(uid, questions, concepts, labels, timestamps, question_counts, rare_cutoff):
    n = len(questions)
    targets = max(n - 1, 0)
    if targets:
        correctness = float(np.mean(labels[1:]))
        switch_rate = float(np.mean(labels[1:] != labels[:-1]))
        rare_fraction = float(np.mean([question_counts.get(q, 0) <= rare_cutoff for q in questions[1:]]))
        multikc_fraction = float(np.mean([len(kcs) > 1 for kcs in concepts[1:]]))
    else:
        correctness = float("nan")
        switch_rate = float("nan")
        rare_fraction = float("nan")
        multikc_fraction = float("nan")

    support = Counter()
    supports = []
    for index, kcs in enumerate(concepts):
        if index:
            # Look up every KC of the current question before updating history:
            # a multi-KC target cannot increase its own support.
            supports.append(float(np.mean([support[kc] for kc in kcs])))
        support.update(kcs)
    mean_support = float(np.mean(supports)) if supports else float("nan")

    all_kcs = set()
    for kcs in concepts:
        all_kcs.update(kcs)

    timestamps_available = timestamps is not None
    if timestamps is not None and n > 1:
        gaps_minutes = np.diff(timestamps) / 60000.0
        mean_log_gap = float(np.mean(np.log2(gaps_minutes + 1.0)))
        large_gap_fraction = float(np.mean(gaps_minutes >= 60.0))
    else:
        mean_log_gap = float("nan")
        large_gap_fraction = float("nan")

    return {
        "orirow": uid,
        "question_targets": int(targets),
        "correctness_posthoc": correctness,
        "switch_rate_posthoc": switch_rate,
        "rare_question_fraction": rare_fraction,
        "distinct_kcs": int(len(all_kcs)),
        "mean_prefix_kc_support": mean_support,
        "mean_log_gap": mean_log_gap,
        "large_gap_fraction": large_gap_fraction,
        "multikc_fraction": multikc_fraction,
        "timestamps_available": bool(timestamps_available),
    }


def _fold_list(value, name):
    if value is None:
        raise ValueError(f"{name} must be nonempty")
    if isinstance(value, (str, bytes)):
        items = [value]
    else:
        try:
            items = list(value)
        except TypeError:
            items = [value]
    if not items:
        raise ValueError(f"{name} must be nonempty")
    return items


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _threshold_value(series, quantile):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    value = float(values.quantile(float(quantile)))
    return value if math.isfinite(value) else None


def build_features(raw, train_folds, eval_folds, rare_quantile=0.25, feature_quantile=0.75):
    """Build post-hoc sequence features for evaluation folds.

    Training and evaluation folds must be disjoint and nonempty.  Question
    frequencies and every grouping quantile come only from training sequences;
    unseen questions have frequency zero and are therefore low-frequency.
    Missing timestamps are not imputed: ``mean_log_gap`` and
    ``large_gap_fraction`` are ``NaN`` and ``timestamps_available`` is ``False``.

    Returns
    -------
    features : pandas.DataFrame
        Indexed by ``orirow`` (``str``), one row per evaluation sequence.
    thresholds : dict
        JSON-safe training-only cutoffs used by :func:`group_masks`.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    missing = [column for column in _RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw is missing required columns: {missing}")
    if raw.empty:
        raise ValueError("raw must contain at least one sequence")
    if raw["uid"].isna().any():
        raise ValueError("uid must not be missing")
    if raw["fold"].isna().any():
        raise ValueError("fold must not be missing")
    uids = [_uid_text(value) for value in raw["uid"]]
    if len(set(uids)) != len(uids):
        raise ValueError("uid must be unique across raw sequences")

    try:
        rare_quantile = float(rare_quantile)
        feature_quantile = float(feature_quantile)
    except (TypeError, ValueError) as exc:
        raise ValueError("rare_quantile and feature_quantile must be numeric") from exc
    if not 0.0 <= rare_quantile <= 1.0:
        raise ValueError("rare_quantile must lie in [0, 1]")
    if not 0.0 <= feature_quantile <= 1.0:
        raise ValueError("feature_quantile must lie in [0, 1]")

    train_list = _fold_list(train_folds, "train_folds")
    eval_list = _fold_list(eval_folds, "eval_folds")
    if set(train_list) & set(eval_list):
        raise ValueError("train_folds and eval_folds must be disjoint")

    work = raw.copy()
    if 'timestamps' not in work:
        work['timestamps'] = None
    work["_uid"] = uids
    train_mask = work["fold"].isin(train_list).to_numpy()
    eval_mask = work["fold"].isin(eval_list).to_numpy()
    if not train_mask.any():
        raise ValueError("No sequence belongs to train_folds")
    if not eval_mask.any():
        raise ValueError("No sequence belongs to eval_folds")

    train_rows = []
    for _, row in work.loc[train_mask].iterrows():
        uid = _uid_text(row["uid"])
        train_rows.append((uid, *_parse_row(row, uid)))
    eval_rows = []
    for _, row in work.loc[eval_mask].iterrows():
        uid = _uid_text(row["uid"])
        eval_rows.append((uid, *_parse_row(row, uid)))

    question_counts = Counter()
    for _, questions, _, _, _ in train_rows:
        question_counts.update(questions)
    if not question_counts:
        raise ValueError("Training folds contain no questions; cannot derive frequency cutoffs")
    rare_cutoff = float(np.quantile(np.asarray(list(question_counts.values()), dtype=float), rare_quantile))

    train_records = [
        _feature_row(uid, questions, concepts, labels, timestamps, question_counts, rare_cutoff)
        for uid, questions, concepts, labels, timestamps in train_rows
    ]
    eval_records = [
        _feature_row(uid, questions, concepts, labels, timestamps, question_counts, rare_cutoff)
        for uid, questions, concepts, labels, timestamps in eval_rows
    ]

    train_features = pd.DataFrame(train_records).set_index("orirow")
    eval_features = pd.DataFrame(eval_records).set_index("orirow")
    eval_features.index = eval_features.index.astype(str)
    eval_features.index.name = "orirow"

    # Keep a stable column order and dtypes for downstream joins.
    for feature in FEATURE_COLUMNS:
        if feature in ("question_targets", "distinct_kcs"):
            eval_features[feature] = eval_features[feature].astype(np.int64)
        else:
            eval_features[feature] = eval_features[feature].astype(float)
    eval_features["timestamps_available"] = eval_features["timestamps_available"].astype(bool)
    eval_features = eval_features[list(FEATURE_COLUMNS) + ["timestamps_available"]]
    eval_features = eval_features.sort_index(kind="mergesort")

    thresholds = {
        "rare_cutoff": rare_cutoff,
        "rare_quantile": rare_quantile,
        "feature_quantile": feature_quantile,
        "train_folds": [_json_scalar(value) for value in train_list],
        "eval_folds": [_json_scalar(value) for value in eval_list],
        "train_sequences": int(len(train_features)),
        "train_questions_observed": int(len(question_counts)),
        "train_timestamp_available": int(train_features["timestamps_available"].sum()),
        "train_timestamp_missing": int((~train_features["timestamps_available"]).sum()),
    }
    for feature in _THRESHOLD_FEATURES:
        thresholds[feature] = _threshold_value(train_features[feature], feature_quantile)
    return eval_features, thresholds


def _threshold(thresholds, key):
    if key not in thresholds:
        return None
    value = thresholds[key]
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"threshold {key!r} must be numeric or null") from exc
    return value if math.isfinite(value) else None


def _feature_mask(paired, column, threshold, comparison):
    if column not in paired.columns:
        raise ValueError(f"paired is missing feature column {column!r}")
    if threshold is None:
        return pd.Series(False, index=paired.index, dtype=bool)
    values = pd.to_numeric(paired[column], errors="coerce")
    with np.errstate(invalid="ignore"):
        mask = comparison(values, threshold)
    return mask.fillna(False).astype(bool)


def group_masks(paired, thresholds):
    """Return overlapping, post-hoc boolean groups for a paired table.

    ``paired`` must be indexed by UID and contain ``baseline_auc``,
    ``candidate_auc``, ``delta`` and the feature columns.  Fixed tails are
    defined solely from baseline AUC; feature groups use training-only
    thresholds.  Missing/undefined features produce ``False`` rather than an
    imputed value.  These masks are explanatory only and must not be used to
    train, weight, or route by complete response/AUC information.
    """
    if not isinstance(paired, pd.DataFrame):
        raise TypeError("paired must be a pandas DataFrame")
    required = ["baseline_auc", "candidate_auc", "delta", *FEATURE_COLUMNS]
    missing = [column for column in required if column not in paired.columns]
    if missing:
        raise ValueError(f"paired is missing required columns: {missing}")
    if paired.index.has_duplicates:
        raise ValueError("paired index (UID) must be unique")
    baseline = pd.to_numeric(paired["baseline_auc"], errors="coerce")
    if not np.isfinite(baseline.to_numpy(dtype=float)).all():
        raise ValueError("baseline_auc must be finite for every paired sequence")

    index = paired.index
    total = len(paired)
    uid_text = pd.Index([_uid_text(value) for value in index], name=index.name)
    ordered = pd.DataFrame(
        {"auc": baseline.to_numpy(dtype=float), "uid": uid_text.to_numpy(dtype=object)},
        index=index,
    ).sort_values(["auc", "uid"], kind="mergesort")

    def tail_mask(fraction, from_top=False):
        size = max(1, int(math.ceil(float(fraction) * total))) if total else 0
        uids = ordered.index[-size:] if from_top else ordered.index[:size]
        return pd.Series(index.isin(uids), index=index, dtype=bool)

    all_mask = pd.Series(True, index=index, dtype=bool)
    masks = {
        "全部主序列": all_mask,
        "固定baseline弱10%": tail_mask(0.10),
        "固定baseline弱20%": tail_mask(0.20),
        "固定baseline弱25%": tail_mask(0.25),
        "固定baseline强25%": tail_mask(0.25, from_top=True),
        "短序列<100题": _feature_mask(paired, "question_targets", 100.0, lambda values, cut: values < cut),
        "长序列≥400题": _feature_mask(paired, "question_targets", 400.0, lambda values, cut: values >= cut),
        "低正确率<.4（事后）": _feature_mask(
            paired, "correctness_posthoc", 0.4, lambda values, cut: values < cut
        ),
        "高切换≥.5（事后）": _feature_mask(
            paired, "switch_rate_posthoc", 0.5, lambda values, cut: values >= cut
        ),
        "低频题比例>训练Q75": _feature_mask(
            paired,
            "rare_question_fraction",
            _threshold(thresholds, "rare_question_fraction"),
            lambda values, cut: values > cut,
        ),
        "时间间隔≥训练Q75": _feature_mask(
            paired, "mean_log_gap", _threshold(thresholds, "mean_log_gap"), lambda values, cut: values >= cut
        ),
        "长中断比例>训练Q75": _feature_mask(
            paired,
            "large_gap_fraction",
            _threshold(thresholds, "large_gap_fraction"),
            lambda values, cut: values > cut,
        ),
        "相关历史覆盖≥训练Q75": _feature_mask(
            paired,
            "mean_prefix_kc_support",
            _threshold(thresholds, "mean_prefix_kc_support"),
            lambda values, cut: values >= cut,
        ),
        "KC种类≥训练Q75": _feature_mask(
            paired, "distinct_kcs", _threshold(thresholds, "distinct_kcs"), lambda values, cut: values >= cut
        ),
        "多KC比例≥训练Q75": _feature_mask(
            paired,
            "multikc_fraction",
            _threshold(thresholds, "multikc_fraction"),
            lambda values, cut: values >= cut,
        ),
    }
    # Preserve the documented order even if Python's insertion order changes.
    return _GroupMasks((name, masks[name]) for name in _GROUP_ORDER)
