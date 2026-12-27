"""Sequence-level fairness metrics.

The module is deliberately self-contained: it depends only on NumPy, pandas,
scikit-learn and the standard library, and never imports project scripts.

Metric conventions used here:

* ``orirow`` is the sequence identity and is always normalised to ``str``.
* A sequence AUC is undefined (``NaN``) for a single-class sequence.  It is
  never replaced by ``0.5``.
* Dispersion is always population dispersion (``ddof=0``).
* Tails use ``ceil(fraction * N)`` members with a stable ``(AUC, UID)`` sort.
* JSON-facing output replaces non-finite numbers with ``None``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


_REQUIRED_EVENT_COLUMNS = ("orirow", "qidx", "late_trues", "late_mean")
_REQUIRED_SEQUENCE_COLUMNS = ("n", "minority", "auc")
_SUMMARY_NUMERIC_FIELDS = (
    "macro_auc",
    "std_ddof0",
    "range",
    "q05",
    "q95",
    "q95_minus_q05",
    "own_bottom10_mean",
    "own_bottom20_mean",
    "range_without_min_and_max",
    "min_auc",
    "max_auc",
)


def _uid_text(value):
    """Return the canonical string identity used by every public function."""
    if value is None:
        raise ValueError("Sequence UID must not be missing")
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        # ``pd.isna`` can be ambiguous for list-like values; UIDs are scalars.
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        raise ValueError("Sequence UID must not be missing")
    if isinstance(value, (bool, np.bool_)):
        text = str(bool(value))
    elif isinstance(value, (int, np.integer)):
        text = str(int(value))
    elif isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Sequence UID must be finite")
        text = str(int(number)) if number.is_integer() else repr(number)
    else:
        text = str(value).strip()
    if not text:
        raise ValueError("Sequence UID must be nonempty")
    return text


def _clean_float(value):
    """Convert to a JSON-safe float (``None`` for NaN/inf)."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _numeric(series, name):
    try:
        values = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    return values


def _validate_events(frame):
    """Validate a per-question prediction frame and return a normalised copy."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    missing = [column for column in _REQUIRED_EVENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    work = frame.copy()
    if work.empty:
        work["_uid"] = pd.Series(dtype=object)
        work["_qidx_text"] = pd.Series(dtype=object)
        return work
    if work["orirow"].isna().any():
        raise ValueError("orirow must not be missing")
    if work["qidx"].isna().any():
        raise ValueError("qidx must not be missing")
    work["_uid"] = [_uid_text(value) for value in work["orirow"]]
    work["_qidx_text"] = work["qidx"].astype(str)
    if work.duplicated(["_uid", "_qidx_text"]).any():
        raise ValueError("frame contains duplicate (orirow, qidx) target identities")

    labels = _numeric(work["late_trues"], "late_trues")
    scores = _numeric(work["late_mean"], "late_mean")
    label_values = labels.to_numpy(dtype=float)
    score_values = scores.to_numpy(dtype=float)
    if not np.isfinite(label_values).all() or not np.isin(label_values, (0.0, 1.0)).all():
        raise ValueError("late_trues must contain only 0/1 labels")
    if not np.isfinite(score_values).all():
        raise ValueError("late_mean must be finite")
    work["late_trues"] = label_values.astype(int)
    work["late_mean"] = score_values
    return work


def _coerce_sequence_table(seq, name="sequence table"):
    """Normalise an index-``orirow`` frame with ``n``, ``minority``, ``auc``."""
    if not isinstance(seq, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = [column for column in _REQUIRED_SEQUENCE_COLUMNS if column not in seq.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    work = seq.copy()
    if "orirow" in work.columns:
        work = work.set_index("orirow")
    if isinstance(work.index, pd.MultiIndex):
        raise ValueError(f"{name} must have a single orirow index")
    uids = [_uid_text(value) for value in work.index]
    if len(set(uids)) != len(uids):
        raise ValueError(f"{name} contains duplicate orirow identities")
    if not uids:
        return pd.DataFrame(
            {"n": pd.Series(dtype=int), "minority": pd.Series(dtype=int), "auc": pd.Series(dtype=float)},
            index=pd.Index([], name="orirow", dtype=object),
        )

    n_values = _numeric(work["n"], f"{name}.n").to_numpy(dtype=float)
    minority_values = _numeric(work["minority"], f"{name}.minority").to_numpy(dtype=float)
    auc_values = _numeric(work["auc"], f"{name}.auc").to_numpy(dtype=float)
    if not np.isfinite(n_values).all() or not np.equal(n_values, np.floor(n_values)).all() or (n_values < 0).any():
        raise ValueError(f"{name}.n must contain non-negative integers")
    if (
        not np.isfinite(minority_values).all()
        or not np.equal(minority_values, np.floor(minority_values)).all()
        or (minority_values < 0).any()
    ):
        raise ValueError(f"{name}.minority must contain non-negative integers")
    if (minority_values > n_values // 2).any():
        raise ValueError(f"{name}.minority cannot exceed half of n")
    if np.isinf(auc_values).any():
        raise ValueError(f"{name}.auc must be finite or NaN; +-inf is invalid")
    if ((auc_values < 0) | (auc_values > 1)).any():
        raise ValueError(f"{name}.auc must be in [0, 1]")

    out = pd.DataFrame(
        {
            "n": n_values.astype(np.int64),
            "minority": minority_values.astype(np.int64),
            "auc": auc_values.astype(float),
        },
        index=pd.Index(uids, name="orirow", dtype=object),
    )
    return out.sort_index(kind="mergesort")


def sequence_table(frame):
    """Return one row per sequence with ``n``, ``minority`` and ``auc``.

    Every sequence present in ``frame`` is retained.  Sequences whose labels are
    all zero or all one have ``auc = NaN``; they are not assigned ``0.5``.
    """
    work = _validate_events(frame)
    rows = []
    for uid, group in work.groupby("_uid", sort=False):
        labels = group["late_trues"].to_numpy(dtype=int)
        scores = group["late_mean"].to_numpy(dtype=float)
        n = int(len(group))
        positives = int(labels.sum())
        minority = int(min(positives, n - positives))
        if 0 < positives < n:
            auc = float(roc_auc_score(labels, scores))
        else:
            auc = float("nan")
        rows.append((uid, n, minority, auc))
    if not rows:
        return pd.DataFrame(
            {"n": pd.Series(dtype=int), "minority": pd.Series(dtype=int), "auc": pd.Series(dtype=float)},
            index=pd.Index([], name="orirow", dtype=object),
        )
    table = pd.DataFrame(rows, columns=["orirow", "n", "minority", "auc"]).set_index("orirow")
    table.index = table.index.astype(str)
    table.index.name = "orirow"
    table["n"] = table["n"].astype(np.int64)
    table["minority"] = table["minority"].astype(np.int64)
    table["auc"] = table["auc"].astype(float)
    return table.sort_index(kind="mergesort")


def _tail_size(n, fraction):
    if n <= 0:
        return 0
    return max(1, int(math.ceil(float(fraction) * n)))


def _ordered_summary_rows(primary):
    """Return (auc values, UIDs) ascending by ``(AUC, UID)``."""
    ordered = (
        primary.assign(_uid=primary.index.astype(str))
        .sort_values(["auc", "_uid"], kind="mergesort")
    )
    return ordered["auc"].to_numpy(dtype=float), ordered["_uid"].to_numpy(dtype=object)


def _summary(primary):
    """Summarise a finite primary sequence cohort with ddof=0 dispersion."""
    values = primary["auc"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Primary cohort contains an undefined (single-class) AUC")
    if len(values) < 1:
        raise ValueError("Primary cohort is empty")
    ordered_values, ordered_uids = _ordered_summary_rows(primary)
    n = len(ordered_values)
    bottom10 = _tail_size(n, 0.10)
    bottom20 = _tail_size(n, 0.20)
    q05 = float(np.quantile(values, 0.05))
    q95 = float(np.quantile(values, 0.95))
    min_auc = float(ordered_values[0])
    max_auc = float(ordered_values[-1])
    min_orirows = [str(uid) for uid in ordered_uids[ordered_values == min_auc]]
    max_orirows = [str(uid) for uid in ordered_uids[ordered_values == max_auc]]
    if n >= 3:
        range_without_min_and_max = float(ordered_values[-2] - ordered_values[1])
    elif n == 2:
        range_without_min_and_max = 0.0
    else:
        range_without_min_and_max = None
    return {
        "macro_auc": float(values.mean()),
        "std_ddof0": float(values.std(ddof=0)),
        "range": float(np.ptp(values)),
        "q05": q05,
        "q95": q95,
        "q95_minus_q05": float(q95 - q05),
        "own_bottom10_mean": float(ordered_values[:bottom10].mean()),
        "own_bottom20_mean": float(ordered_values[:bottom20].mean()),
        "range_without_min_and_max": _clean_float(range_without_min_and_max),
        "min_auc": min_auc,
        "max_auc": max_auc,
        "min_orirows": min_orirows,
        "max_orirows": max_orirows,
    }


def overall(frame, min_targets=2, min_minority=1):
    """Compute pooled and primary-cohort sequence statistics.

    ``min_targets`` and ``min_minority`` define the primary subset from the
    baseline sequence table.  At least three two-class primary sequences are
    required; otherwise ``ValueError`` is raised.  The result is JSON-safe.
    """
    if isinstance(min_targets, bool) or not isinstance(min_targets, (int, np.integer)) or min_targets < 0:
        raise ValueError("min_targets must be a non-negative integer")
    if isinstance(min_minority, bool) or not isinstance(min_minority, (int, np.integer)) or min_minority < 0:
        raise ValueError("min_minority must be a non-negative integer")
    work = _validate_events(frame)
    table = sequence_table(work)
    if work.empty:
        pooled_auc = None
    else:
        labels = work["late_trues"].to_numpy(dtype=int)
        if np.unique(labels).size == 2:
            pooled_auc = float(roc_auc_score(labels, work["late_mean"].to_numpy(dtype=float)))
        else:
            pooled_auc = None
    primary = table[
        (table["n"] >= int(min_targets))
        & (table["minority"] >= int(min_minority))
        & (table["minority"] > 0)
    ]
    if len(primary) < 3:
        raise ValueError(f"Primary subset requires at least 3 two-class sequences, found {len(primary)}")
    summary = _summary(primary)
    single = work[work["_uid"].isin(table.index[table.minority == 0])]
    return {
        "single_class_events": len(single),
        "single_class_brier": (float(((single.late_mean - single.late_trues)**2).mean())
                               if len(single) else None),
        "pooled_auc": _clean_float(pooled_auc),
        "events": int(len(work)),
        "total_sequences": int(len(table)),
        "two_class_sequences": int((table["minority"] > 0).sum()),
        "single_class_sequences": int((table["minority"] == 0).sum()),
        "primary_n": int(len(primary)),
        **summary,
    }


def _difference(candidate, baseline):
    if candidate is None or baseline is None:
        return None
    return _clean_float(float(candidate) - float(baseline))


def _ci_column(draws, column):
    values = np.asarray(draws, dtype=float)[:, column]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [None, None]
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return [_clean_float(lower), _clean_float(upper)]


def compare_sequences(
    baseline_seq,
    candidate_seq,
    min_targets=2,
    min_minority=1,
    bootstrap=500,
    seed=42,
):
    """Compare two sequence tables on an exactly aligned primary cohort.

    Alignment is by full UID set, never by an inner join: missing or extra
    sequences raise ``ValueError``.  ``n`` and ``minority`` must agree exactly
    for every aligned sequence.  The primary subset is defined from the
    baseline table, and fixed tails keep their baseline membership both in the
    point estimates and in the paired orirow bootstrap.
    """
    if isinstance(min_targets, bool) or not isinstance(min_targets, (int, np.integer)) or min_targets < 0:
        raise ValueError("min_targets must be a non-negative integer")
    if isinstance(min_minority, bool) or not isinstance(min_minority, (int, np.integer)) or min_minority < 0:
        raise ValueError("min_minority must be a non-negative integer")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, (int, np.integer)) or bootstrap < 0:
        raise ValueError("bootstrap must be a non-negative integer")

    baseline = _coerce_sequence_table(baseline_seq, "baseline_seq")
    candidate = _coerce_sequence_table(candidate_seq, "candidate_seq")
    if len(baseline) != len(candidate) or set(baseline.index) != set(candidate.index):
        missing = sorted(set(baseline.index) - set(candidate.index))
        extra = sorted(set(candidate.index) - set(baseline.index))
        raise ValueError(
            "Sequence tables must be fully aligned; "
            f"missing from candidate={missing[:10]}, extra in candidate={extra[:10]}"
        )
    candidate = candidate.loc[baseline.index]
    n_match = np.array_equal(baseline["n"].to_numpy(), candidate["n"].to_numpy())
    minority_match = np.array_equal(baseline["minority"].to_numpy(), candidate["minority"].to_numpy())
    if not n_match or not minority_match:
        mismatch = baseline.index[
            (baseline["n"].to_numpy() != candidate["n"].to_numpy())
            | (baseline["minority"].to_numpy() != candidate["minority"].to_numpy())
        ].tolist()
        raise ValueError(f"n/minority must match exactly; mismatched UIDs={mismatch[:10]}")

    primary_mask = (
        (baseline["n"] >= int(min_targets))
        & (baseline["minority"] >= int(min_minority))
        & (baseline["minority"] > 0)
    )
    base_primary = baseline.loc[primary_mask]
    cand_primary = candidate.loc[primary_mask]
    if len(base_primary) < 3:
        raise ValueError(f"Primary subset requires at least 3 two-class sequences, found {len(base_primary)}")

    a = base_primary["auc"].to_numpy(dtype=float)
    b = cand_primary["auc"].to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Primary cohort contains an undefined (single-class) AUC")
    n = len(a)
    delta = b - a

    base_summary = _summary(base_primary)
    cand_summary = _summary(cand_primary)

    # Stable ascending (AUC, UID) order: the frame is already index-sorted.
    order = np.argsort(a, kind="stable")
    weak10 = order[: _tail_size(n, 0.10)]
    weak20 = order[: _tail_size(n, 0.20)]
    strong25 = order[-_tail_size(n, 0.25) :]

    deltas = {}
    for field in _SUMMARY_NUMERIC_FIELDS:
        deltas[field] = _difference(cand_summary[field], base_summary[field])
    fixed_bottom10 = float(delta[weak10].mean())
    fixed_bottom20 = float(delta[weak20].mean())
    fixed_top25 = float(delta[strong25].mean())
    deltas["fixed_baseline_bottom10_mean"] = _clean_float(fixed_bottom10)
    deltas["fixed_baseline_bottom20_mean"] = _clean_float(fixed_bottom20)
    deltas["fixed_baseline_top25_mean"] = _clean_float(fixed_top25)

    covariance = float(np.cov(a, delta, ddof=0)[0, 1])
    gain_variance = float(np.var(delta, ddof=0))
    variance_delta = float(np.var(b, ddof=0) - np.var(a, ddof=0))
    variance = {
        "covariance_twice": _clean_float(2.0 * covariance),
        "gain_variance": _clean_float(gain_variance),
        "variance_delta": _clean_float(variance_delta),
        "reconstruction_error": _clean_float(variance_delta - gain_variance - 2.0 * covariance),
    }

    def at_least_zero(value):
        return value is not None and value >= 0.0

    def strictly_below_zero(value):
        # Avoid calling roundoff from an equal-gain transformation an improvement.
        return value is not None and value < -1e-12

    checks = {
        "std_reduced": strictly_below_zero(deltas["std_ddof0"]),
        "range_reduced": strictly_below_zero(deltas["range"]),
        "macro_preserved": at_least_zero(deltas["macro_auc"]),
        "fixed_weak_preserved": at_least_zero(deltas["fixed_baseline_bottom10_mean"]),
        "own_tail_preserved": at_least_zero(deltas["own_bottom10_mean"]),
        "strong_preserved": at_least_zero(deltas["fixed_baseline_top25_mean"]),
    }

    # Keep the protected-tail checks for explicitly filtered historical reports.
    diagnostics = {}
    if (min_targets, min_minority) == (2, 1):
        for key in ("fixed_weak_preserved", "own_tail_preserved", "strong_preserved"):
            diagnostics[key] = checks.pop(key)

    ci95 = {}
    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(int(bootstrap)):
            indices = rng.integers(0, n, size=n)
            x = a[indices]
            y = b[indices]
            d = y - x
            fixed10 = d[np.isin(indices, weak10)]
            fixed25 = d[np.isin(indices, strong25)]
            fixed20 = d[np.isin(indices, weak20)]
            draws.append(
                (
                    float(y.std(ddof=0) - x.std(ddof=0)),
                    float(d.mean()),
                    float(fixed10.mean()) if fixed10.size else np.nan,
                    float(fixed25.mean()) if fixed25.size else np.nan,
                    float(fixed20.mean()) if fixed20.size else np.nan,
                    float(np.sort(y)[:len(weak20)].mean()-np.sort(x)[:len(weak20)].mean()),
                )
            )
        ci95 = {
            "std_delta": _ci_column(draws, 0),
            "macro_delta": _ci_column(draws, 1),
            "fixed_bottom10_delta": _ci_column(draws, 2),
            "fixed_top25_delta": _ci_column(draws, 3),
            "fixed_bottom20_delta": _ci_column(draws, 4),
            "own_bottom20_delta": _ci_column(draws, 5),
        }

    return {
        "baseline": base_summary,
        "candidate": cand_summary,
        "deltas": deltas,
        "N": int(n),
        "improved": int((delta > 1e-12).sum()),
        "worsened": int((delta < -1e-12).sum()),
        "tied": int((np.abs(delta) <= 1e-12).sum()),
        "decline_counts": {
            "0.001": int((delta < -0.001).sum()),
            "0.005": int((delta < -0.005).sum()),
            "0.01": int((delta < -0.01).sum()),
        },
        "worst_delta": _clean_float(delta.min()),
        "best_delta": _clean_float(delta.max()),
        "variance": variance,
        "ci95": ci95,
        "checks": checks,
        "group_diagnostics": diagnostics,
        "point_pass_without_pooled": bool(all(checks.values())),
        "strict_no_decline": bool(np.all(delta >= -1e-12)),
    }
