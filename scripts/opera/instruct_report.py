"""Verify the four embedding conditions against paired historical predictions."""

import numpy as np
from full3_report import build, runs, labels, read, write, R
from full3_verify import bootstrap
from compare import compare
from prepare import digest

D = R / "embed1"
NAMES = {
    "plain-stem": "Qwen 题干",
    "guide-stem": "Qwen 题干加指令",
    "plain-all": "Qwen 整题",
    "guide-all": "Qwen 整题加指令",
}
KEYS = ["windowauclate_mean", "macro", "std", "span"]


def report():
    out = D / "report"
    out.mkdir(exist_ok=True)
    sections = []
    pairs = []
    for tag, name in NAMES.items():
        path = D / "runs" / tag
        if not (path / "validation_window/all_results.json").exists():
            assert (
                tag.endswith("-all")
                and read(
                    D
                    / "runs"
                    / tag.replace("-all", "-stem")
                    / "validation_window/vs-bge.json"
                )["passed"]
            )
            continue
        meta = read(D / "vectors" / tag / "manifest.json")
        assert meta["coverage"] == 1 and not meta["truncated"]
        assert (
            digest(D / "vectors" / tag / "question_embeddings_overall.npy")
            == meta["sha256"]
        )
        runs[tag] = path
        labels[tag] = name
        refs = ["text", "flash"]
        if tag.endswith("all"):
            refs.append(tag.replace("all", "stem"))
        if tag.startswith("guide") and tag.replace("guide", "plain") in runs:
            refs.append(tag.replace("guide", "plain"))
        pairs.extend((tag, b) for b in refs)
    for b in dict.fromkeys(b for a, b in pairs):
        sections.append(
            dict(
                title="相对" + labels[b],
                baseline=b,
                trials=[b] + [t for t, k in pairs if k == b],
            )
        )
    ci = bootstrap(output=out / "bootstrap.npz", pairs=pairs)["pooled_auc_delta_CI95"]
    summary = [
        "# Qwen3-Embedding-0.6B 教学指令实验",
        "",
        "jiuzhang_grade3 中文，DKT，fold 0 开发验证，seed 42，训练折 1–4。原生题目窗口 late_mean 后 Python round4。327 人共 5063 个目标，219 位双类别学生计算个人指标，108 位单类学生的 491 个目标仅计入整体。所有组个人 AUC 端点见表。",
        "",
        "整题含题干、选项、标准答案和知识点。指令要求关注推理步骤、先修技能和潜在误区。仅输出向量。四项新实验均为本地编码，末 token 向量做 L2 归一化后乘以 BGE 题干平均范数，1024 维，覆盖 9292 题。编码器固定，语义表和投影随 DKT 训练。Flash 组为已有生成解释再用 BGE 编码的参照，缺失 49 题，无法单独归因于编码器。",
        "",
        "|方法|训练/最佳轮|windowauclate_mean|学生均值|标准差|极差|端点|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in ["id", "text", "flash"] + [k for k in NAMES if k in runs]:
        r = read(runs[t] / "validation_window/all_results.json")
        summary.append(
            f"|{labels[t]}|{r['epochs']}/{r['best_epoch']}|"
            + "|".join(f"{r[k]:.6f}" for k in KEYS)
            + f"|{r['low']}–{r['high']}|"
        )
    summary += [
        "",
        "按学生配对重采样 5000 次。区间仅反映本次验证学生的抽样不确定性。四项标准要求前两项不降、后两项严格下降。",
        "",
        "|方案减对照|整体变化|95% 区间|均值变化|标准差变化|极差变化|改善/退化/持平|通过|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    records = {}
    for a, b in pairs:
        c = compare(runs[b] / "validation_window", runs[a] / "validation_window")
        del c["students"]
        lo, hi = ci[a + "_vs_" + b]
        records[a + "_vs_" + b] = dict(c, ci=[lo, hi])
        summary.append(
            f"|{labels[a]} − {labels[b]}|{c['delta'][KEYS[0]]:+.6f}|[{lo:+.6f}, {hi:+.6f}]|"
            + "|".join(f"{c['delta'][k]:+.6f}" for k in KEYS[1:])
            + f"|{c['better']}/{c['worse']}/{c['equal']}|{c['passed']}|"
        )
    write(out / "paired.json", records)
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    build(out, list(runs), sections)


if __name__ == "__main__":
    report()
