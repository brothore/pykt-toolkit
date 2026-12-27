"""Compare matched student predictions. Include tied scores and one-class coverage."""

import json
import sys
from pathlib import Path

from explain import save


def compare(base, other):
    def read(d, f):
        return json.loads((d / (f + ".json")).read_text())

    a, b = [read(d, "all_results") for d in (base, other)]
    if a["split"] != b["split"] or a["source_hash"] != b["source_hash"]:
        raise ValueError("different development splits")
    for k in ["model", "seed", "fold", "hidden", "batch", "lr", "dropout", "fusion"]:
        if a["config"][k] != b["config"][k]:
            raise ValueError(k)
    x, y = [read(d, "predictions") for d in (base, other)]
    if x.keys() != y.keys():
        raise ValueError("different UIDs")
    for u in x:
        if [t[:2] for t in x[u]] != [t[:2] for t in y[u]]:
            raise ValueError("mismatched targets")
    l, r = [read(d, "scores") for d in (base, other)]
    if l.keys() != r.keys():
        raise ValueError("different coverage")
    changes = {u: r[u] - l[u] for u in l}
    diff = {k: b[k] - a[k] for k in ["windowauclate_mean", "macro", "std", "span"]}
    return {
        "delta": diff,
        "better": sum(v > 1e-12 for v in changes.values()),
        "worse": sum(v < -1e-12 for v in changes.values()),
        "equal": sum(abs(v) <= 1e-12 for v in changes.values()),
        "passed": diff["windowauclate_mean"] >= 0
        and diff["macro"] >= 0
        and diff["std"] < -1e-12
        and diff["span"] < -1e-12,
        "students": changes,
    }


if __name__ == "__main__":
    for run in sys.argv[2:]:
        result = compare(Path(sys.argv[1]), Path(run))
        save(Path(run) / "comparison.json", result)
        del result["students"]
        print(run, result)
