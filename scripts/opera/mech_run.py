"""Run a pre-registered lane; only an audited candidate stops further exploration."""

import os, sys, time, subprocess
from pathlib import Path
from cross_stage import R, DATA, I, read, digest, save, compare

D = R / "mech2"
V = R / "embed1/vectors/plain-all"
REF = {"akt": R / "cross1/akt/plain-all", "dkt": R / "embed1/runs/plain-all"}
TAGS = ["item", "history", "both", "repeat", "local", "sham"]


def pre():
    import torch
    from train import sequences
    from model import Questions
    from mech_model import Mechanism, ARMS

    assert list(ARMS) == TAGS
    t = next(
        t
        for _, t, n in sequences(
            DATA, I, "train_valid_sequences_quelevel.csv", 0, "train"
        )
        if n >= 12
    )
    q, r = t[:2, :12].unsqueeze(1)
    for name, ref in REF.items():
        cfg = read(ref / "validation_window/all_results.json")["config"]
        for path, h in cfg["hashes"].items():
            if Path(path).name == "train.py":
                path = D / "src/train.py"
            assert digest(Path(path)) == h, path
        for tag in TAGS:
            table = Questions(I, V, "full", 64)
            m = Mechanism(table, name, 64, 0.2, "concat", tag).eval()
            y = m(q, r)
            q2 = q.clone()
            q2[:, 7:] = 0
            r2 = r.clone()
            r2[:, 6:] = 1 - r2[:, 6:]
            torch.testing.assert_close(y[:, :6], m(q2, r2)[:, :6], atol=1e-6, rtol=0)
            y.sum().backward()
            assert table.semantic.weight.grad.norm() > 0 and torch.isfinite(y).all()
            print(name, tag, "verified")
    save(
        D / "ready.json",
        {
            str(p.resolve()): digest(p)
            for p in [
                Path(a)
                for a in [
                    "train.py",
                    "windows.py",
                    "model.py",
                    "mech_model.py",
                    "mech_run.py",
                ]
            ]
            + [
                V / "manifest.json",
                I / "map.json",
                DATA / "train_valid_sequences_quelevel.csv",
            ]
        },
    )


def run(name):
    for k, h in read(D / "ready.json").items():
        assert digest(Path(k)) == h
    root = D / name
    root.mkdir(exist_ok=True)

    def call(args, cpu=False):
        env = os.environ.copy()
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, "-u", *map(str, args)]
        with subprocess.Popen(cmd, env=env) as p:
            with (root / "events.jsonl").open("a") as f:
                import json

                print(
                    json.dumps(dict(time=time.time(), pid=p.pid, cmd=cmd, cpu=cpu)),
                    file=f,
                )
            if p.wait():
                raise RuntimeError(cmd)

    for k in TAGS:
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
                    V,
                    "--model",
                    name,
                    "--mode",
                    "full",
                    "--variant",
                    k,
                    "--device",
                    "cuda",
                ]
            )
        if not (val / "all_results.json").exists():
            call(["windows.py", out], True)
        c = compare(REF[name] / "validation_window", val)
        save(val / "vs-ref.json", c)
        r = read(val / "all_results.json")
        print(
            "DONE",
            k,
            r["epochs"],
            r["windowauclate_mean"],
            r["macro"],
            r["std"],
            c["passed"],
            time.time(),
            flush=True,
        )
        if c["passed"] and k != "sham":
            break


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        pre()
    else:
        run(sys.argv[1])
