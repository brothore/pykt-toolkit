"""Read only the archived fold-0 scores and bootstrap to reproduce the three report tables."""

import numpy as np
from compare import compare
from full3_report import runs, R, read


def main():
    D = R / "embed1"
    names = [
        "随机 ID",
        "BGE 题干冻结",
        "BGE 题干微调",
        "Flash 解释微调",
        "Flash 解释冻结",
        "Qwen 解释微调",
        "Q 题干",
        "Q 题干＋指令",
        "Q 整题",
        "Q 整题＋指令",
    ]
    for k in ["plain-stem", "guide-stem", "plain-all", "guide-all"]:
        runs[k] = D / "runs" / k
    A = [d / "validation_window" for d in runs.values()]
    b = np.load(D / "report/bootstrap.npz")
    t = [
        "|编号与输入|训练/最佳轮|windowauclate_mean|ACC|学生均值|总体标准差|极差|单类 Brier|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    z = [
        "|编号|AUC 为 0 / 1 的人数|短序列均值|长序列均值|相对 ID 改善/退化/持平|",
        "|---|---:|---:|---:|---:|",
    ]
    for i, d in enumerate(A):
        r = read(d / "all_results.json")
        assert [
            r[k]
            for k in [
                "targets",
                "students",
                "two_class",
                "single_class",
                "single_targets",
                "low",
                "high",
            ]
        ] == [5063, 327, 219, 108, 491, 0, 1]
        t.append(
            f"|{i} {names[i]}|{r['epochs']}/{r['best_epoch']}|"
            + "|".join(
                f"{r[k]:.6f}"
                for k in [
                    "windowauclate_mean",
                    "acc",
                    "macro",
                    "std",
                    "span",
                    "single_brier",
                ]
            )
            + "|"
        )
        s = read(d / "scores.json")
        p = read(d / "predictions.json")
        assert abs(np.mean(list(s.values())) - r["macro"]) < 1e-12
        x = [s[u] for u in s if len(p[u]) < 100]
        y = [s[u] for u in s if len(p[u]) >= 100]
        c = compare(A[0], d)
        z.append(
            f"|{i}|{list(s.values()).count(0)} / {list(s.values()).count(1)}|{np.mean(x):.6f}|{np.mean(y):.6f}|{c['better']}/{c['worse']}/{c['equal']}|"
        )
    assert (len(x), len(y)) == (211, 8)
    j = [
        "|方案减对照|整体变化|整体变化 95% 区间|均值变化|标准差变化|极差变化|改善/退化/持平|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, k in [
        (1, 0),
        (2, 0),
        (2, 1),
        (3, 2),
        (4, 1),
        (3, 4),
        (5, 2),
        (3, 5),
        (6, 2),
        (7, 6),
        (8, 6),
        (9, 8),
        (9, 7),
        (7, 2),
        (8, 2),
        (9, 2),
        (9, 3),
        (9, 4),
        (7, 3),
    ]:
        c = compare(A[k], A[i])
        assert not c["passed"]
        lo, hi = np.quantile(b[list(runs)[i]] - b[list(runs)[k]], [0.025, 0.975])
        j.append(
            f"|{i} − {k}|{c['delta']['windowauclate_mean']:+.6f}|[{lo:+.6f}, {hi:+.6f}]|"
            + "|".join(f"{c['delta'][q]:+.6f}" for q in ["macro", "std", "span"])
            + f"|{c['better']}/{c['worse']}/{c['equal']}|"
        )
    print("\n\n".join("\n".join(v) for v in [t, j, z]))


if __name__ == "__main__":
    main()
