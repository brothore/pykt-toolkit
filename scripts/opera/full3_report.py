"""Verify raw fold/UID and prediction alignment and build a development report."""

import csv
import os
import subprocess
import sys
from pathlib import Path
from full3_stage import F, R, DATA, read, write

SKILL = (
    Path(__file__).resolve().parents[2]
    / "skills/sequence-fairness-report/scripts/build_report.py"
)
runs = {
    "id": R / "runs/dev-id",
    "frozen-text": R / "v4/runs/frozen",
    "text": R / "v4/runs/text",
    **{t: F / "runs" / t for t in ("flash", "flash-frozen", "qwen")},
}
labels = {
    "id": "随机题目 ID 嵌入",
    "frozen-text": "冻结中文题干向量",
    "text": "微调中文题干向量",
    "flash": "微调 Flash 题干及选项解释向量",
    "flash-frozen": "冻结 Flash 题干及选项解释向量",
    "qwen": "微调本地 Qwen 题干及选项解释向量",
}


def build(
    out,
    selected,
    extra_sections=(),
    *,
    backbone="dkt",
    paths=None,
    descriptions=None,
    reference="id",
    reference_title="随机嵌入对照",
):
    out.mkdir(parents=True, exist_ok=True)
    ids = read(DATA / "keyid2idx.json")
    users = {str(v): k for k, v in ids["uid"].items()}
    original = {v: k for k, v in ids["questions"].items()}
    mapping = read(R / "v4/items/3/map.json")
    raw = DATA / "train_valid_quelevel.csv"
    with raw.open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["uid"] for r in rows}) == len(rows)
    assert {int(r["fold"]) for r in rows} == set(range(5))
    valid = [r for r in rows if r["fold"] == "0"]
    trials = []
    for t in selected:
        d = (paths or runs)[t] / "validation_window"
        result = read(d / "all_results.json")
        cfg = result["config"]
        assert (
            result["split"] == "validation_window"
            and cfg["model"] == backbone
            and cfg["fold"] == 0
            and cfg["seed"] == 42
            and not cfg["test"]
        )
        y = read(d / "predictions.json")
        assert {users[r["uid"]] for r in valid} == set(y)
        with (out / f"{t}.tsv").open("w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(
                ["orirow", "qidx", "questions", "concepts", "late_trues", "late_mean"]
            )
            for r in valid:
                qs, cs, rs = [
                    r[k].split(",") for k in ("questions", "concepts", "responses")
                ]
                preds = y[users[r["uid"]]]
                assert len(qs) == len(cs) == len(rs) == 1 + len(preds)
                for j, (q, label, p) in enumerate(preds, 1):
                    assert (
                        q
                        == mapping["_".join(original[int(i)] for i in qs[j].split("_"))]
                        and int(rs[j]) == label
                    )
                    w.writerow(
                        [
                            r["uid"],
                            j,
                            qs[j],
                            cs[j].replace("_", ","),
                            label,
                            round(p, 4),
                        ]
                    )
        trials.append(
            dict(
                id=t,
                model=backbone,
                family=backbone.upper(),
                description=(descriptions or labels)[t],
                seed=42,
                epochs=result["epochs"],
                selected_epoch=result["best_epoch"],
                predictions=f"{t}.tsv",
                evidence_files=[str(d / "predictions.json")],
                all_results_json=str(d / "all_results.json"),
                expected_metrics=dict(
                    pooled_auc=result["windowauclate_mean"],
                    primary_n=result["two_class"],
                    macro_auc=result["macro"],
                    std_ddof0=result["std"],
                    range=result["span"],
                ),
            )
        )
    sections = [dict(title=reference_title, baseline=reference, trials=selected)]
    if "flash" in selected:
        sections.append(
            dict(
                title="教学解释相对题干的增量",
                baseline="text",
                trials=[t for t in ("text", "flash", "qwen") if t in selected],
            )
        )
    if "flash-frozen" in selected:
        sections.extend(
            [
                dict(
                    title="冻结时的解释增量",
                    baseline="frozen-text",
                    trials=["frozen-text", "flash-frozen"],
                ),
                dict(
                    title="Flash 语义微调增量",
                    baseline="flash-frozen",
                    trials=["flash-frozen", "flash"],
                ),
            ]
        )
    if "qwen" in selected:
        sections.append(
            dict(title="生成器比较", baseline="qwen", trials=["qwen", "flash"])
        )
    sections.extend(extra_sections)
    for section in sections:
        ref = section["baseline"]
        section["comparisons"] = [
            dict(id=f"{t}_vs_{ref}", baseline=ref, candidate=t)
            for t in section["trials"]
            if t != ref
        ]
    write(
        out / "manifest.json",
        dict(
            title=f"OPERA 三年级中文题库 {backbone.upper()} 开发验证",
            scope=dict(
                dataset="jiuzhang_grade3",
                fold=0,
                split="development",
                evaluation_unit="question",
                context="原生题目窗口，最长 200 步，剔除首题，概率按 Python round4 计分",
                target_keys=["orirow", "qidx"],
                min_targets=2,
                min_minority=1,
                ddof=0,
            ),
            raw_sequences=str(raw),
            train_folds=[1, 2, 3, 4],
            eval_folds=[0],
            trials=trials,
            sections=sections,
            method_notes=[
                "仅开发验证。原始 UID 经 keyid2idx 一一对应，按序核验题目与标签。未用正式测试数据选模。",
                "单种子。生成模型、数据版本与论文有差异。未进行专家评审。",
            ],
            analysis=dict(bootstrap=500, bootstrap_seed=42, min_group_n=30),
        ),
    )
    subprocess.run(
        [
            sys.executable,
            SKILL,
            "--manifest",
            out / "manifest.json",
            "--output-dir",
            out / "audit",
            "--report",
            out / "report.md",
        ],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )


if __name__ == "__main__":
    n = int(sys.argv[1])
    build(F / f"report{n}", list(runs)[:n])
