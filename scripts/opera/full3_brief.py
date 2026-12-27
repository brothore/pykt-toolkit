"""Independently check saved results by counting positive-negative pairs."""

import sys

import numpy as np

from full3_report import labels, runs
from full3_stage import F, compare, read, write


def auc(y, p):
    positives = np.array(p)[np.array(y) == 1]
    neg = np.sort(np.array(p)[np.array(y) == 0])
    return sum(
        float(np.searchsorted(neg, positives, side=s).sum()) for s in ("left", "right")
    ) / (2 * len(neg) * len(positives))


def make(n):
    tags = list(runs)[:n]
    lines = [
        "# OPERA 三年级中文题库 · DKT 开发验证",
        "",
        "fold 0，seed 42，最长 200 步，按原生窗口重建每名学生的预测序列，首题不计分。整体 AUC 取 windowauclate_mean。327 人共 5,063 个目标，219 名双类别学生等权计算个人指标。另 108 名单类别学生共 491 个目标仅计入整体指标。所有概率按 Python round4 计分。",
        "",
        "| 输入 | 训练轮次 / 选中轮次 | 整体 AUC | ACC | 个人 AUC 均值 | 总体标准差 | 极差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    details = {}
    for tag in tags:
        d = runs[tag] / "validation_window"
        r = read(d / "all_results.json")
        y = []
        p = []
        scores = []
        for records in read(d / "predictions.json").values():
            _, l, v = zip(*records)
            v = [round(s, 4) for s in v]
            y.extend(l)
            p.extend(v)
            if len(set(l)) == 2:
                scores.append(auc(l, v))
        assert len(y) == 5063 and len(scores) == 219
        for key, val in zip(
            ["windowauclate_mean", "macro", "std", "span"],
            [auc(y, p), np.mean(scores), np.std(scores), np.ptp(scores)],
        ):
            assert abs(r[key] - val) < 1e-12, tag
        lines.append(
            f"| {labels[tag]} | {r['epochs']} / {r['best_epoch']} | "
            + " | ".join(
                f"{r[k]:.6f}"
                for k in ("windowauclate_mean", "acc", "macro", "std", "span")
            )
            + " |"
        )
    lines += [
        "",
        "## 配对差异",
        "",
        "按左侧方案减右侧对照计算，个人 AUC 变化绝对值不超过 1e−12 计为持平。",
        "",
        "| 比较 | 整体 AUC 变化 | 个人均值变化 | 标准差变化 | 改善 / 退化 / 持平 |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, b in [
        ("flash", "text"),
        ("flash-frozen", "frozen-text"),
        ("flash-frozen", "text"),
        ("flash", "flash-frozen"),
        ("flash", "id"),
        ("flash-frozen", "id"),
        ("qwen", "text"),
        ("flash", "qwen"),
    ]:
        if a not in tags or b not in tags:
            continue
        c = compare(runs[b] / "validation_window", runs[a] / "validation_window")
        del c["students"]
        details[a + "_vs_" + b] = c
        lines.append(
            f"| {labels[a]} − {labels[b]} | "
            + " | ".join(
                f"{c['delta'][k]:+.6f}" for k in ["windowauclate_mean", "macro", "std"]
            )
            + f" | {c['better']} / {c['worse']} / {c['equal']} |"
        )
    lines += [
        "",
        "## 结论与边界",
        "",
        "Flash 两组相对各自题干对照的整体和个人均值均提高，个人标准差也上升，极差均为 1，未达到联合验收标准。微调版相对微调题干的配对个人均值差 95% 区间为 [+0.019435, +0.075838]，冻结版相对冻结题干为 [−0.008242, +0.053277]。按学生配对重采样 500 次，区间不含跨种子波动。",
        "",
        "Flash 解释用 PrimaLabs MXFP4。9,213 题直接合格，30 题仅删除未评分知识点名称后合格，共 9,243 / 9,292。49 题使用随机嵌入，涉及验证集 35 个目标。1 条编码文本发生截断，719 题触发自动告警。未做专家复核，未用学生真实记录生成解释。",
        "",
        "与论文的生成模型、题库语言、审核流程及实验范围有差异。这是单折、单种子开发验证，不能据此推断正式测试增益或量化精度优劣。",
    ]
    write(F / f"report{n}/paired.json", details)
    write(F / f"report{n}/brief.md", ("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    make(int(sys.argv[1]))
