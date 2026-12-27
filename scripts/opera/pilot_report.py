"""Report a finished pilot even if the validation gate rejected it."""

import json
import sys
from collections import Counter
from pathlib import Path

from audit_pilot import audit
from explain import sample, save
from prepare import digest


def report(root, trial):
    if not (trial / "summary.json").exists():
        raise RuntimeError("pilot interrupted before producing a summary")
    audit(root, trial)
    checked = json.loads((trial / "audit.json").read_text())
    stats = json.loads((trial / "summary.json").read_text())
    if checked["valid"] != stats["valid"] or stats["count"] != checked["total"]:
        raise ValueError("pilot summary and validated outputs disagree")
    attempts = Counter()
    missing = []
    inputs = 0
    generated = 0
    hashes = {}
    for folder, q in sample(root / "items", 100):
        key = f"{folder.parent.name}/{q['id']}"
        dest = folder / f"{q['id']}.json"
        for failed in folder.glob(str(q["id"]) + ".fail*"):
            usage = json.loads(failed.read_text())["raw"]["usage"]
            generated += usage["completion_tokens"]
            inputs += usage["prompt_tokens"]
        if not dest.exists():
            missing.append(key)
            continue
        record = json.loads(dest.read_text())
        attempts[record["attempt"] + 1] += 1
        generated += record["usage"]["completion_tokens"]
        inputs += record["usage"]["prompt_tokens"]
        hashes[key] = digest(dest)
    save(trial / "output_hashes.json", hashes)
    summary = {
        "valid": checked["valid"],
        "total": checked["total"],
        "per_grade": checked["per_grade"],
        "accepted_by_attempt": dict(attempts),
        "missing": missing,
        "flagged_count": len(checked["flagged"]),
        "passes_structure": checked["passes_structure"],
        "external_review": False,
        "inputs_including_retries": inputs,
        "outputs_including_retries": generated,
        "seconds": stats["seconds"],
        "estimated_remaining_gpu_days": checked["expected_remaining_days"],
    }
    save(trial / "report.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
