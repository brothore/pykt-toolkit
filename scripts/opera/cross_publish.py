"""Produce shareable summaries without any student-level inputs or identifiers."""

import shutil, zipfile
from pathlib import Path
from cross_stage import D, R, arms, read
from cross_report import LABELS


def make():
    lines = [
        "# OPERA 跨骨干复现与收益机理",
        "",
        (D / "conclusion.md").read_text(),
        "",
        "## 可比性与边界",
        "",
        "九章三年级中文 jiuzhang_grade3，fold 0 开发验证，训练折 1–4，seed 42。随机 ID、BGE 题干、两种生成器的 BGE 平均向量、四个直接向量输入构成预先指定的八组。另有一组置换对照。无正式测试、无新增 API 请求。DKT 为前一轮同口径实验。",
        "",
        "沿用 pyKT 的 DKVMN 参数层和 AKT Architecture。DKVMN 有 32 个记忆槽，AKT 一层四头。使用统一题目级预测头，题目和正误拼接后线性适配，学生状态再与下一题表示拼接，经两层 MLP 和 BCE 训练。隐藏维 64，batch 64，Adam 0.001，dropout 0.2，最多 200 轮，常规验证 AUC 改善超过 0.001 时更新，耐心 10 轮。骨干内匹配初始化和训练流程。未复制官方加法、AKT 的独立 Rasch 难度项或原论文多折设置。",
        "",
        "Q 表示 Qwen3-Embedding-0.6B，整题拼入选项、标准答案和知识点。直接向量按末 token 归一化并匹配 BGE 题干平均范数。英文教学指令要求关注推理、先修技能和误区，未生成文本。生成式两组分别用 DeepSeek Flash 和 Qwen3.5-9B 生成逐项解释，BGE 独立取每段 CLS 后等权平均，缺失 49 和 53 题按预先登记随机回退。未完成多评委和人工验收。所有语义表可训练，离线编码器不参与反向传播。",
        "",
        "按原 UID、题号和标签逐项复核。常规验证选模 5060 个目标，报告使用独立复算的原生窗口 late_mean 后 Python round4，主字段 windowauclate_mean。327 人共 5063 个目标。219 名双类别学生等权，标准差 ddof=0。108 名单类别学生共 491 个目标只进入整体和单类 Brier。端点均为 0 和 1。整体和学生均值须不降，标准差和极差均下降超过 1e−12。个人 AUC 绝对变化不超过 1e−12 计为持平。",
        "",
        "## 三种骨干的整体 AUC",
        "",
        "|输入|DKT|DKVMN|AKT|",
        "|---|---:|---:|---:|",
    ]
    old = {
        "id": R / "runs/dev-id",
        "text": R / "v4/runs/text",
        **{k: R / "full3/runs" / k for k in ["flash", "qwen"]},
    }
    for k in list(arms)[:-1]:
        vals = [
            read(p / "validation_window/all_results.json")
            for p in [old.get(k, R / "embed1/runs" / k), D / "dkvmn" / k, D / "akt" / k]
        ]
        assert all(v["source_hash"] == vals[0]["source_hash"] for v in vals)
        lines.append(
            "|"
            + LABELS[k]
            + "|"
            + "|".join(
                f"{v['windowauclate_mean']:.6f} ({v['epochs']}/{v['best_epoch']})"
                for v in vals
            )
            + "|"
        )
    lines += [
        "",
        "括号为训练轮数和选中轮数。表格内所有差值均按未显示舍入的结果计算。下表的 95% 区间按学生整段有放回配对抽样 5000 次，未做多重校正，不能反映重新训练、生成样本、置换或数据划分的变化。",
        "",
        "## 如何读机理实验",
        "",
        "1. 固定 9292 行向量的集合，用 seed 421 随机置换所有行并保证没有题保留原向量，重新训练。比较正确映射与置换，可检验题目对应关系的作用。置换与随机 ID 还同时改变了维度、投影及优化，不宜解释为单独参数量的作用。",
        "2. AUC 等于随机正负样本对排序正确的概率，平分计半。5179720 对中仅 85880 对来自同一人，其余为跨人对。两部分按对数加权可以还原整体。学生均值则每人一票。另一种切法固定题目，只有 445 道双类别题共 1718 对，谨慎解释。",
        "3. 训练未见、1–5 次、6 次以上按训练序列中包括上下文的题目暴露计数，分别有 713、2225、2125 个开发目标。组内独立评价，无法直接加权还原整体。共同覆盖仅保留两路解释都可用的 4999 个目标，仍沿用原训练权重。",
        "4. 抹平正误将选中模型的两个回答嵌入替换为二者均值，保持题序、位置、问题和权重不变，重新前向。改变了输入分布，保留了出题策略所携带的信息，不能把差值当作个性化建模的因果效应。",
        "",
    ]
    for name in ["dkvmn", "akt"]:
        lines.extend(
            [
                (D / name / "report/summary.md").read_text(),
                "### 补充分组差值及 95% 区间",
                "",
                "text 为 BGE 题干。plain 和 guide 分别为无指令和有指令，stem 和 all 分别为题干和整题，perm 为置换。cold 表示训练序列中未见的题目。此表为事后探索。",
                "",
                (D / name / "subgroups.md").read_text(),
            ]
        )
    lines += [
        "## 静态题目预测能力",
        "",
        "该诊断没有时序骨干，不参与正式 KT 排名。仅以训练掩码内的答对标签拟合。首行为每道题训练答对率按全局均值平滑 5 次，未见题给全局均值。其余行固定初始向量，逐行单位化，按训练出现次数加权，以带截距岭回归拟合答对标签，正则为 1。没有输入学生标识或历史。线性分数用于排序，无法区分题目难度、课程位置和学生选择效应。",
        "",
        "|输入|全体排序 AUC|学生均值|未见题 AUC|",
        "|---|---:|---:|---:|",
    ]
    for k, r in read(D / "probe.json").items():
        label = "题目答对率" if k == "id" else LABELS[k].replace("微调", "")
        lines.append(
            f"|{label}|{r['auc']:.6f}|{r['student']['macro']:.6f}|{r['zero']['auc']:.6f}|"
        )
    dest = D / "final.md"
    dest.write_text("\n".join(lines) + "\n")
    out = Path("/mnt/data")
    shutil.copyfile(dest, out / "OPERA-cross1.md")
    files = [
        dest,
        D / "plan.md",
        D / "diagnostics.md",
        D / "probe.json",
        D / "tests.log",
        D / "revision",
    ]
    for n in ("dkvmn", "akt"):
        files += [
            D / n / p
            for p in (
                "report/pairs.json",
                "report/bootstrap.npz",
                "report/summary.md",
                "subgroups.json",
                "subgroups.md",
            )
        ]
    with zipfile.ZipFile(out / "OPERA-cross1.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, str(p.relative_to(D)))
        for p in Path.cwd().glob("cross*.py"):
            z.write(p, "scripts/" + p.name)
        for p in ["test_cross.py", "full3_report.py", "full3_verify.py"]:
            z.write(p, "scripts/" + p)
    with zipfile.ZipFile(out / "OPERA-cross1.zip") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    make()
