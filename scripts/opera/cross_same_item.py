"""Compare positive vs negative predictions for the identical item across different students."""

from collections import defaultdict
from cross_stage import read, arms, D, save
from cross_report import LABELS


def pair_score(records):
    rows = defaultdict(lambda: [[], []])
    for uid, hist in records.items():
        for q, y, p in hist:
            rows[q][y].append((uid, round(p, 4)))
    pairs = [
        (a > b) + 0.5 * (a == b)
        for neg, pos in rows.values()
        for u, a in pos
        for v, b in neg
        if u != v
    ]
    assert len(pairs) == 1635
    return sum(pairs) / len(pairs)


def make():
    cols = [
        "## 固定题目、比较不同学生",
        "",
        "同题正负对中有 83 对来自同一学生重复答题。排除后剩 1635 对。每对等权，平分计半。这个子集只覆盖重复出现且既有正确又有错误的题目，同一名学生也可多次参与，样本对不独立。",
        "",
        "|输入|DKVMN 正常|DKVMN 抹平|AKT 正常|AKT 抹平|",
        "|---|---:|---:|---:|---:|",
    ]
    results = {}
    for k in arms:
        values = []
        for n in ("dkvmn", "akt"):
            for f in ("validation_window/predictions.json", "neutral.json"):
                values.append(pair_score(read(D / n / k / f)))
        results[k] = values
        cols.append("|" + LABELS[k] + "|" + "|".join(f"{p:.6f}" for p in values) + "|")
    save(D / "same-item.json", results)
    (D / "same-item.md").write_text("\n".join(cols) + "\n")


if __name__ == "__main__":
    make()
