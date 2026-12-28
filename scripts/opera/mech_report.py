"""Matched-window audit, student bootstrap, exposure and repeated-item diagnostics."""

import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from full3_report import build
from full3_verify import bootstrap
from mech_run import D, REF, read, save, compare, TAGS
from cross_mechanism import windows

LABEL = {
    "base": "原始整题",
    "item": "题目项",
    "history": "历史项",
    "both": "双项",
    "repeat": "双项＋重复",
    "local": "再加相似题",
    "sham": "打乱相似图",
}
PAIRS = [
    ("both", "item"),
    ("both", "history"),
    ("repeat", "both"),
    ("local", "repeat"),
    ("sham", "repeat"),
    ("local", "sham"),
]


def groups(paths):
    data, counts = windows()
    masks = {}
    for u, t, n in data:
        ids = t[0, :n].tolist()
        for j in range(1, n):
            if t[2, j]:
                masks.setdefault(u, []).append(
                    (ids[j], ids[j] in ids[:j], counts[ids[j]] == 0)
                )
    rows = []
    for tag, d in paths.items():
        records = read(d / "validation_window/predictions.json")
        events = []
        for u in sorted(records):
            assert [x[0] for x in masks[u]] == [x[0] for x in records[u]]
            for (_, repeat, cold), (_, y, s) in zip(masks[u], records[u]):
                events.append([repeat, cold, y, round(s, 4)])
        a, b, y, p = np.array(events).T
        metrics = {}
        for k, m in [
            ("repeat", a == 1),
            ("first", a == 0),
            ("unseen", b == 1),
            ("seen", b == 0),
        ]:
            metrics[k] = dict(
                n=int(sum(m)),
                auc=float(roc_auc_score(y[m], p[m])),
                brier=float(np.mean((y[m] - p[m]) ** 2)),
            )
        rows.append((tag, metrics))
    return dict(rows)


def run(name, root=D, tags=TAGS, ref=None, extras=PAIRS, labels=LABEL):
    out = root / name / "report"
    out.mkdir(exist_ok=True)
    paths = {"base": ref or REF[name]}
    for k in tags:
        path = root / name / k
        if not (path / "validation_window/all_results.json").exists():
            assert read(list(paths.values())[-1] / "validation_window/vs-ref.json")[
                "passed"
            ]
            break
        paths[k] = path
    extra = [(a, b) for a, b in extras if a in paths and b in paths]
    sections = [
        dict(title=f"{labels[a]} 与 {labels[b]}", baseline=b, trials=[b, a])
        for a, b in extra
    ]
    build(
        out,
        list(paths),
        sections,
        backbone=name,
        paths=paths,
        descriptions=labels,
        reference="base",
        reference_title="同骨干匹配对照",
    )
    pairs = [(k, "base") for k in list(paths)[1:]] + extra
    ci = bootstrap(
        output=out / "bootstrap.npz", pairs=pairs, paths=paths, reference="base"
    )["pooled_auc_delta_CI95"]
    groupscores = groups(paths)
    save(out / "groups.json", groupscores)
    reference = read(paths["base"] / "validation_window/predictions.json")
    users = sorted(reference)
    w = np.random.default_rng(42).multinomial(
        len(users), np.full(len(users), 1 / len(users)), size=5000
    )
    macro = {}
    table = [
        f"## {name.upper()} 开发验证",
        "",
        "|配置|训练/最佳轮|windowauclate_mean|学生均值|标准差|极差|0/1 人数|ACC|单类 Brier|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, d in paths.items():
        v = d / "validation_window"
        r = read(v / "all_results.json")
        s = read(v / "scores.json")
        assert r["targets"] == 5063 and len(s) == 219 and r["single_targets"] == 491
        macro[tag] = (w @ np.array([s.get(u, 0) for u in users])) / (
            w @ np.array([float(u in s) for u in users])
        )
        ends = [list(s.values()).count(t) for t in (0, 1)]
        table.append(
            f"|{labels[tag]}|{r['epochs']}/{r['best_epoch']}|"
            + "|".join(
                f"{r[k]:.6f}" for k in ("windowauclate_mean", "macro", "std", "span")
            )
            + f"|{ends[0]}/{ends[1]}|{r['acc']:.6f}|{r['single_brier']:.6f}|"
        )
    table += [
        "",
        "|左减右|整体变化 [95% 区间]|均值变化 [95% 区间]|标准差变化|极差变化|改善/退化/持平|通过|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    paired = {}
    for a, b in pairs:
        c = compare(paths[b] / "validation_window", paths[a] / "validation_window")
        del c["students"]
        lo, hi = ci[a + "_vs_" + b]
        ml, mh = np.quantile(macro[a] - macro[b], [0.025, 0.975])
        paired[a + "_vs_" + b] = dict(c, ci=[lo, hi], macro_ci=[ml, mh])
        e = c["delta"]
        table.append(
            f"|{labels[a]} − {labels[b]}|{e['windowauclate_mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]|{e['macro']:+.5f} [{ml:+.5f}, {mh:+.5f}]|{e['std']:+.5f}|{e['span']:+.5f}|{c['better']}/{c['worse']}/{c['equal']}|{c['passed']}|"
        )
    save(out / "paired.json", paired)
    table += [
        "",
        "|配置|"
        + "|".join(f"{k} ({m['n']})" for k, m in groupscores["base"].items())
        + "|",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, gs in groupscores.items():
        table.append(
            "|"
            + labels[tag]
            + "|"
            + "|".join(f"{m['auc']:.6f}" for m in gs.values())
            + "|"
        )
    (out / "summary.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
