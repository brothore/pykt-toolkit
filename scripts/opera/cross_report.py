"""Aggregate paired development comparisons and fixed-weight interventions."""

import sys
from cross_stage import D, arms, read, save, compare
from full3_report import build, labels
from full3_verify import bootstrap

LABELS = {
    **labels,
    "plain-stem": "Q 题干",
    "guide-stem": "Q 题干加指令",
    "plain-all": "Q 整题",
    "guide-all": "Q 整题加指令",
    "perm": "Q 整题加指令行置换",
}
PAIRS = [
    ("text", "id"),
    ("flash", "text"),
    ("qwen", "text"),
    ("flash", "qwen"),
    ("plain-stem", "text"),
    ("guide-stem", "plain-stem"),
    ("plain-all", "plain-stem"),
    ("guide-all", "plain-all"),
    ("guide-all", "guide-stem"),
    ("guide-all", "text"),
    ("guide-all", "flash"),
    ("guide-all", "qwen"),
    ("guide-all", "perm"),
    ("perm", "id"),
]
KEYS = ["windowauclate_mean", "macro", "std", "span"]


def run(name):
    paths = {k: D / name / k for k in arms}
    out = D / name / "report"
    out.mkdir(exist_ok=True)
    sections = []
    for b in ("plain-stem", "guide-stem", "plain-all", "flash", "perm"):
        sections.append(
            dict(
                title="相对" + LABELS[b],
                baseline=b,
                trials=[b] + [t for t, k in PAIRS if k == b],
            )
        )
    build(out, list(paths), sections, backbone=name, paths=paths, descriptions=LABELS)
    ci = bootstrap(output=out / "bootstrap.npz", pairs=PAIRS, paths=paths)[
        "pooled_auc_delta_CI95"
    ]
    lines = [
        f"## {name.upper()} 开发验证",
        "",
        "|输入|训练/最佳轮|windowauclate_mean|学生均值|标准差|极差|ACC|单类 Brier|0/1 端点人数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    diag = [
        "### 固定权重及分组诊断",
        "",
        "|输入|同人对|跨人对|同题对|训练未见|1–5 次|6 次以上|抹平正误后整体|抹平后学生均值|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in paths.items():
        v = d / "validation_window"
        r = read(v / "all_results.json")
        s = list(read(v / "scores.json").values())
        assert r["low"] == 0 and r["high"] == 1
        lines.append(
            f"|{LABELS[k]}|{r['epochs']}/{r['best_epoch']}|"
            + "|".join(f"{r[m]:.6f}" for m in KEYS + ["acc", "single_brier"])
            + f"|{s.count(0)}/{s.count(1)}|"
        )
        rec = read(d / "mechanism.json")
        a = rec["observed"]
        n = rec["neutral"]
        assert a["student"]["pairs"] == 85880 and a["pairs"] == 5179720
        diag.append(
            "|"
            + LABELS[k]
            + "|"
            + "|".join(
                f"{v:.6f}"
                for v in [
                    a["student"]["same"],
                    a["student"]["different"],
                    a["item"]["same"],
                    a["zero"]["auc"],
                    a["few"]["auc"],
                    a["many"]["auc"],
                    n["auc"],
                    n["student"]["macro"],
                ]
            )
            + "|"
        )
    lines += [
        "",
        "### 匹配对照",
        "",
        "|候选减对照|整体变化|95% 区间|均值变化|标准差变化|极差变化|改善/退化/持平|通过|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    paired = {}
    for a, b in PAIRS:
        c = compare(paths[b] / "validation_window", paths[a] / "validation_window")
        del c["students"]
        lo, hi = ci[a + "_vs_" + b]
        paired[a + "_vs_" + b] = dict(c, ci=[lo, hi])
        lines.append(
            f"|{LABELS[a]} − {LABELS[b]}|{c['delta'][KEYS[0]]:+.6f}|[{lo:+.6f}, {hi:+.6f}]|"
            + "|".join(f"{c['delta'][k]:+.6f}" for k in KEYS[1:])
            + f"|{c['better']}/{c['worse']}/{c['equal']}|{c['passed']}|"
        )
    save(out / "pairs.json", paired)
    (out / "summary.md").write_text("\n".join(lines + [""] + diag) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
