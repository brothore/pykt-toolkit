"""Bounded option-fusion and semantic-neighbor trials against the original Flash average."""

import os
import subprocess
import sys
import time
from pathlib import Path
from compare import compare
from full3_stage import DATA, F
from option_vectors import D, I, V, read, write, digest
from option_tables import A, B

LABEL = {
    "base": "Flash 等权平均",
    "half": "A1 题干占半",
    "role": "A2 正误分组",
    "swap": "A3 错位分组",
    "stem": "B1 题干邻居",
    "option": "B2 解释邻居",
    "random": "B3 置换解释图",
}
PAIRS = [
    ("role", "half"),
    ("role", "swap"),
    ("option", "stem"),
    ("option", "random"),
    ("stem", "random"),
]


def inputs(route):
    if route == "flash":
        return D, I, V
    if route == "direct":
        import qoption_vectors as qv

        return qv.D, qv.I, qv.V
    raise ValueError(route)


def baseline(name, route):
    if route == "direct":
        return F.parent / (
            "embed1/runs/plain-all" if name == "dkt" else "cross1/akt/plain-all"
        )
    return F / "runs/flash" if name == "dkt" else F.parent / "cross1/akt/flash"


def pre(route):
    D, I, V = inputs(route)
    import torch
    from train import sequences
    from model import Questions, Opera

    seq = sequences(DATA, I, "train_valid_sequences_quelevel.csv", 0, "train")
    t = next(t for _, t, n in seq if n >= 10)
    q, r = t[:2, :10].unsqueeze(1)

    def table(path):
        torch.manual_seed(42)
        return Questions(I, path, "full", 64)

    ref = table(V)
    ids = torch.arange(9292).view(-1, 1)
    for k in A + B:
        v = table(D / k)
        assert torch.equal(v.missing, ref.missing)
        if k in B:
            with torch.no_grad():
                for batch in ids.split(256):
                    torch.testing.assert_close(v(batch), ref(batch), atol=0, rtol=0)
            i = int((~v.missing).nonzero()[0])
            v.representation(torch.tensor([[i]])).sum().backward()
            grad = v.semantic.weight.grad
            assert torch.all(grad[v.neighbors[i]] == 0.125) and torch.all(grad[i] == 1)
            assert (grad.abs().sum(1) > 0).sum() == 5
            v.zero_grad()
        for name in ("dkt", "akt"):
            torch.manual_seed(43)
            m = Opera(v, name).eval()
            y = m(q, r)
            q2 = q.clone()
            q2[:, 6:] = 0
            r2 = r.clone()
            r2[:, 5:] = 1 - r2[:, 5:]
            torch.testing.assert_close(y[:, :5], m(q2, r2)[:, :5], atol=1e-6, rtol=0)
            y.sum().backward()
            assert torch.isfinite(y).all() and v.semantic.weight.grad.norm() > 0
            v.zero_grad()
        print(k, "verified", flush=True)
    paths = (
        [
            Path(p).resolve()
            for p in (
                "model.py",
                "train.py",
                "windows.py",
                "option_run.py",
                "option_tables.py",
                "option_vectors.py",
            )
        ]
        + [D / k / "manifest.json" for k in A + B]
        + [
            I / "items.json",
            I / "map.json",
            DATA / "train_valid_sequences_quelevel.csv",
        ]
    )
    write(D / "ready.json", {str(p): digest(p) for p in paths})


def run(name, route):
    D, I, _ = inputs(route)
    for path, h in read(D / "ready.json").items():
        assert digest(Path(path)) == h
    root = D / name
    root.mkdir(exist_ok=True)

    def call(args, cpu=False):
        cmd = [sys.executable, "-u", *map(str, args)]
        env = os.environ.copy()
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        with subprocess.Popen(cmd, env=env) as child:
            print(time.time(), child.pid, cmd, flush=True)
            if child.wait():
                raise RuntimeError(cmd)

    for group in (A, B):
        for k in group:
            out = root / k
            val = out / "validation_window"
            if not (out / "all_results.json").exists():
                call(
                    [
                        "train.py",
                        DATA,
                        I,
                        out,
                        "--semantic",
                        D / k,
                        "--model",
                        name,
                        "--mode",
                        "full",
                        "--device",
                        "cuda",
                    ]
                )
            if not (val / "all_results.json").exists():
                call(["windows.py", out], True)
            c = compare(baseline(name, route) / "validation_window", val)
            write(val / "vs-ref.json", c)
            r = read(val / "all_results.json")
            assert (
                r["targets"] == 5063
                and r["two_class"] == 219
                and not r["config"]["test"]
            )
            print(
                "DONE",
                k,
                r["epochs"],
                r["windowauclate_mean"],
                r["macro"],
                r["std"],
                time.time(),
                flush=True,
            )
            if c["passed"] and k not in ("swap", "random"):
                break


def report(name, route):
    D, _, _ = inputs(route)
    from mech_report import run as summarize

    tags = [
        k
        for k in A + B
        if (D / name / k / "validation_window/all_results.json").exists()
    ]
    for group in (A, B):
        assert group[0] in tags
        completed = [k for k in group if k in tags]
        if len(completed) != len(group):
            assert read(D / name / completed[-1] / "validation_window/vs-ref.json")[
                "passed"
            ]
    labels = LABEL.copy()
    if route == "direct":
        labels.update(
            base="Qwen 整题无指令",
            half="A1 题干和各项等权",
            stem="B1 无指令整题邻居",
            option="B2 有指令整题邻居",
            random="B3 置换有指令图",
        )
    summarize(name, D, tags, baseline(name, route), PAIRS, labels)


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        pre(sys.argv[2])
    elif sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2])
