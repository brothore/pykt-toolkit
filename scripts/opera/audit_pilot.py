"""Audit local pilot without substituting syntax checks for expert judgement."""

import json
import sys
from collections import Counter
from pathlib import Path

from arithmetic import check_solution, distractor_warnings
from explain import sample, save, validate


def warnings_for(y):
    issues = ["check arithmetic: " + expr for expr in check_solution(y)]
    issues.extend(distractor_warnings(y))
    answers = list(y["analysis"].values())
    if len({v["reasoning"].strip() for v in answers}) < len(answers):
        issues.append("duplicate reasoning")
    if any(len(v["reasoning"].strip()) < 6 for v in answers):
        issues.append("short reasoning")
    if any(len(v["reasoning"]) > 1500 for v in answers):
        issues.append("verbose reasoning")
    if (
        len(
            {
                e["suggestion"]
                for v in answers
                for e in v.get("error_analysis", {}).get("error_types", [])
            }
        )
        == 1
        and len(answers) > 2
    ):
        issues.append("repeated advice")
    return issues


def audit(root, trial):
    jobs = sample(root / "items", 100)
    reasons = Counter()
    by_grade = Counter()
    reviews = []
    token_count = 0
    for d, q in jobs:
        path = d / (str(q["id"]) + ".json")
        for failed in d.glob(str(q["id"]) + ".fail*"):
            reasons[json.loads(failed.read_text())["error"][:120]] += 1
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        y = result["output"]
        validate(q, y)
        token_count += result["usage"]["completion_tokens"]
        issues = warnings_for(y)
        if issues:
            reviews.append([d.parent.name, q["id"], issues])
        by_grade[d.parent.name] += 1
    summary = {
        "valid": sum(by_grade.values()),
        "total": len(jobs),
        "per_grade": by_grade,
        "retry_errors": reasons,
        "flagged": reviews,
        "tokens": token_count,
        "expert_review": False,
    }
    if (trial / "summary.json").exists():
        meta = json.loads((trial / "summary.json").read_text())
        n = sum(
            not q.get("invalid", False)
            for g in ["3", "45", "7"]
            for q in json.loads((root / "items" / g / "items.json").read_text())
        )
        summary["expected_remaining_days"] = (
            (n - summary["valid"]) * meta["seconds_per_new_valid"] / 86400
        )
        summary["passes_structure"] = summary["valid"] >= 297
        save(trial / "audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
