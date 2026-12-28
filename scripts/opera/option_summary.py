"""Export aggregate results. Local student-level reports are not published."""

from pathlib import Path
import shutil
import zipfile
from option_run import D, inputs, read


def report():
    out = Path("/mnt/data")
    q = inputs("direct")[0]
    lines = [
        "# OPERA 的选项语义融合与跨题迁移",
        "",
        (D / "findings.md").read_text(),
        "",
        "## 试验边界",
        "",
        "jiuzhang_grade3 中文，训练折 1–4，开发折 0，seed 42，DKT 与 AKT。仅改语义初始化或训练时的向量共享。沿用原始 concat、隐藏维 64、dropout 0.2、batch 64、Adam 0.001、BCE、常规验证 AUC 提升超过 0.001 更新、耐心 10 轮。未加入难度分支、额外学生统计或后验校准。静态题库可见，不含任何个人作答，当前标签和未来历史不作为预测输入。正式测试没有用于选择。",
        "",
        "窗口由 pyKT 原生题目序列构造。327 人 5063 个目标，late_mean 后 Python round4，整体字段 windowauclate_mean。219 名双类别学生等权，个人 AUC 的总体标准差 ddof=0。108 名单类学生 491 个目标保留在整体和单类 Brier。四指标联合标准要求整体、个人均值不降，标准差及原始极差下降超过 1e−12。个人变化阈值为 ±1e−12。95% 区间按学生配对有放回抽样 5000 次，未校正多重比较，不涵盖重训和置换的不确定性。",
        "",
        "## A　保留选项身份",
        "",
        "Flash 路线复用 9243 道题的生成解释。中文 BGE 逐段取 CLS 共 39981 个向量，其中 1 段截断。复算原等权表的最大绝对差低于 0.000002。49 道无解释题均按原缺失清单随机回退。A1 将一半权重给题干，其余均分给解释。",
        "",
        "Qwen3-Embedding-0.6B 路线覆盖 9292 道题。原始整题对照一次编码题干、选项、标准答案和知识点。A1 使用独立题干向量及 30910 条带题干和知识点的单选项文本，末 token 归一化后等权平均，无生成解释和截断，未给编码器提供答案。与整题对照同时改变了答案信息、文本切分和池化，不能归因于单个因素。",
        "",
        "两路 A2 都把一半权重给题干、四分之一给正确项、四分之一均分给干扰项。A3 用固定随机干扰项占据正确项位置，仍保留全部分量。两选项题权重不变。所有新表匹配各自原始向量的逐题范数。A2 减 A3 是相同文本与权重集合下的角色对照，不代表使用了学生实际选项。",
        "",
        "## B　只让邻居共享训练变化",
        "",
        "设初始向量为 E₀，当前查找表为 E。题目 i 输入投影层前取 Eᵢ + 0.5 × meanⱼ(Eⱼ − E₀ⱼ)，j 为 4 个固定语义近邻。初始表示逐题相同。梯度检查确认本题和四个邻居的系数分别为 1 和 0.125。近邻用全题库静态特征确定，排除本题和缺失题。B3 置换 B2 图节点，保留边数和度分布，题目向量映射不变。B2 减 B3 检查邻接关系，B2 减原始对照检查净收益。",
        "",
        "Flash B1 用题干，B2 用独立归一化的正确解释与错误解释均值拼成检索特征。Qwen B1 用无指令整题，B2 只在检索时改用教学指令整题。Qwen B1、B2、B3 供给骨干的初始表均为同一无指令整题表。两路线不同编码器、输入和覆盖，不能仅凭绝对分数判定生成器优劣。",
        "",
        "下表的 repeat 和 first 分别指预测窗口内重复或首次遇到此题。unseen 和 seen 按训练序列是否出现过此题划分。组内仅作诊断。所有主表端点保留原始取值。",
        "",
    ]
    for route, title in [
        ("flash", "Flash 解释与中文 BGE"),
        ("direct", "Qwen 直接编码"),
    ]:
        root = inputs(route)[0]
        lines += [
            f"# {title}",
            "",
            f"B1 与 B2 四邻居重叠率为 {read(root / 'neighbors.json')['overlap']:.2%}。",
            "",
        ]
        for name in ["dkt", "akt"]:
            r = read(root / name / "audit.json")
            lines += [
                (root / name / "report/summary.md").read_text(),
                "### 额外配对检查",
                "",
                "|左减右|未见题变化 [95% 区间]|",
                "|---|---:|",
            ]
            for key, label in [
                ("role_vs_swap", "A2 − A3"),
                ("option_vs_stem", "B2 − B1"),
                ("option_vs_random", "B2 − B3"),
                ("option_vs_base", "B2 − 原始"),
                ("stem_vs_base", "B1 − 原始"),
            ]:
                if key in r["pairs"]:
                    x, l, h = r["pairs"][key]["cold"]
                    lines.append(f"|{label}|{x:+.5f} [{l:+.5f}, {h:+.5f}]|")
            if route == "direct":
                g = r["scores"]["guided"]
                lines += [
                    "",
                    f"原有指令整题直接编码对照训练 {g['epochs']} 轮，选中第 {g['best_epoch']} 轮，整体 {g['windowauclate_mean']:.6f}，个人均值 {g['macro']:.6f}，标准差 {g['std']:.6f}，极差 {g['span']:.2f}。",
                ]
                if "option_vs_guided" in r["pairs"]:
                    x, l, h = r["pairs"]["option_vs_guided"]["all"]
                    lines.append(
                        f"B2 相对直接输入指令整题向量的整体变化 {x:+.5f} [{l:+.5f}, {h:+.5f}]，含字段使用位置和训练图的共同差异。"
                    )
            lines += [""]
    final = D / "summary.md"
    final.write_text("\n".join(lines))
    shutil.copyfile(final, out / "OPERA-AB.md")
    with zipfile.ZipFile(out / "OPERA-AB.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(final, final.name)
        for route in ("flash", "direct"):
            root = inputs(route)[0]
            for n in ("dkt", "akt"):
                for p in (
                    "audit.json",
                    "report/summary.md",
                    "report/paired.json",
                    "report/bootstrap.npz",
                    "report/groups.json",
                ):
                    z.write(root / n / p, route + "/" + n + "/" + p)
            for p in ("neighbors.json", "components.json"):
                z.write(root / p, route + "/" + p)
        for p in [
            *Path.cwd().glob("*option*.py"),
            Path("model.py"),
            Path("semantic_ab.md"),
        ]:
            z.write(p, "scripts/" + p.name)
    with zipfile.ZipFile(out / "OPERA-AB.zip") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    report()
