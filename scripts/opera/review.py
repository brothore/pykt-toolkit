"""Offline review forms. No API calls. Each judge must cover the same sample."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from explain import save, validate
from prepare import rows

DIMENSIONS = ["correctness", "diagnosis", "usefulness", "clarity"]
WEIGHTS = np.array([0.3, 0.3, 0.2, 0.2])


def score(records):
    for r in records:
        if any(type(r[k]) != int or not 1 <= r[k] <= 5 for k in DIMENSIONS):
            raise ValueError("expected integer Likert ratings")
        if type(r["hallucination"]) != bool:
            raise ValueError("expected hallucination flag")
    values = np.array([[r[k] for k in DIMENSIONS] for r in records])
    means = values.mean(0)
    quality = float(WEIGHTS @ (means - 0.5 * values.std(0) / means))
    rate = float(np.mean([r["hallucination"] for r in records]))
    return {
        "means": dict(zip(DIMENSIONS, means.tolist())),
        "score": quality,
        "hallucination_rate": rate,
        "passed": quality >= 4 and rate < 0.07,
    }


def sample(d, src, count=200):
    difficulty = defaultdict(set)
    for row in rows(next(src.glob("grade*csv"))):
        difficulty[row["question_id"]].add(row["difficulty"])
    groups = defaultdict(list)
    for q in json.loads((d / "items.json").read_text()):
        if q.get("invalid"):
            continue
        level = difficulty[q["qid"]]
        key = (next(iter(level)) if len(level) == 1 else "unknown", len(q["options"]))
        groups[key].append(q)
    rng = random.Random(42)
    selected = []
    total = sum(map(len, groups.values()))
    if total < count:
        raise ValueError("insufficient population")
    end = 0
    for key, group in sorted(groups.items()):
        end += len(group)
        selected.extend(rng.sample(group, round(end * count / total) - len(selected)))
    result = []
    for q in selected:
        y = json.loads((d / "explanations" / f"{q['id']}.json").read_text())["output"]
        validate(q, y)
        result.append(
            {
                "question": q,
                "output": y,
                "ratings": dict.fromkeys(DIMENSIONS + ["hallucination"]),
            }
        )
    return result


def identity(entry):
    data = {k: entry[k] for k in ("question", "output")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def assess(form, judges):
    if len(judges) < 2:
        raise ValueError("two independent reviews required")
    expected = {identity(r) for r in form}
    if len(expected) != len(form) or not form:
        raise ValueError("duplicate or empty form")
    reports = {}
    for name, records in judges.items():
        if {identity(r) for r in records} != expected or len(records) != len(form):
            raise ValueError("sample mismatch")
        reports[name] = score([r["ratings"] for r in records])
    return {"judges": reports, "passed": all(r["passed"] for r in reports.values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("items", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("reviews", type=Path, nargs="*")
    args = p.parse_args()
    form = sample(args.items, args.source)
    if args.reviews:
        form = assess(
            form, {str(v.resolve()): json.loads(v.read_text()) for v in args.reviews}
        )
    if args.out.exists():
        raise FileExistsError(args.out)
    save(args.out, form)
