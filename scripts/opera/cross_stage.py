"""Finite two-stage OPERA study. Run preflight on CPU before queueing lanes."""

import json, os, sys, time, subprocess
from pathlib import Path
import numpy as np
from prepare import digest
from explain import save
from compare import compare
from full3_stage import R, F, DATA

D = R / "cross1"
I = R / "v4/items/3"
Q = R / "embed1/vectors"
arms = {
    "id": None,
    "text": R / "v4/text/3",
    "flash": F / "flash/vectors",
    "qwen": F / "qwen/vectors",
    **{k: Q / k for k in ["plain-stem", "guide-stem", "plain-all", "guide-all"]},
    "perm": D / "perm",
}


def read(p):
    return json.loads(p.read_text())


def items(k):
    return F / k / "validated" if k in ("flash", "qwen") else I


def preflight():
    import torch
    from model import Questions, Opera
    from train import sequences

    torch.manual_seed(42)
    d = arms["perm"]
    d.mkdir(exist_ok=False)
    (d / "data").mkdir()
    p = arms["guide-all"] / "question_embeddings_overall.npy"
    m = read(p.parent / "manifest.json")
    assert digest(p) == m["sha256"]
    a = np.load(p)
    ix = np.arange(len(a))
    rng = np.random.default_rng(421)
    while np.any(ix == np.arange(len(a))):
        ix = rng.permutation(len(a))
    np.save(d / "index.npy", ix)
    dest = d / p.name
    np.save(dest, a[ix])
    save(d / "data/no_q.json", [])
    save(
        d / "manifest.json",
        dict(
            m,
            qa="intentional derangement",
            sha256=digest(dest),
            source_sha256=digest(p),
            index=digest(d / "index.npy"),
        ),
    )
    seq = sequences(DATA, I, "train_valid_sequences_quelevel.csv", 0, "train")
    t = next(t for u, t, n in seq if n >= 10)
    q, r = t[:2, :10].unsqueeze(1)
    for k, f in arms.items():
        assert digest(items(k) / "map.json") == digest(I / "map.json")
        table = Questions(
            items(k), f, read(f / "manifest.json")["mode"] if f else "id", 64
        )
        if k != "guide-all":
            continue
        for name in ("dkvmn", "akt"):
            model = Opera(table, name).eval()
            a = model(q, r)
            r2 = r.clone()
            r2[:, 5:] = 1 - r2[:, 5:]
            q2 = q.clone()
            q2[:, 6:] = 0
            torch.testing.assert_close(
                a[:, :5], model(q2, r2)[:, :5], atol=1e-6, rtol=0
            )
            a.sum().backward()
            assert table.semantic.weight.grad.abs().sum() > 0
            table.zero_grad()
            print(name, "causal and gradient OK")
    save(
        D / "ready.json",
        {
            str(p): digest(p)
            for p in [
                Path(__file__).resolve(),
                Path("train.py").resolve(),
                Path("model.py").resolve(),
                Path("windows.py").resolve(),
                *[v / "manifest.json" for v in arms.values() if v],
            ]
        },
    )


def lane(name):
    assert name in ("akt", "dkvmn")
    for p, h in read(D / "ready.json").items():
        assert digest(Path(p)) == h
    root = D / name
    root.mkdir(exist_ok=True)

    def call(cmd, cpu=False):
        env = os.environ.copy()
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        print(time.time(), cmd, flush=True)
        with subprocess.Popen([sys.executable, "-u", *map(str, cmd)], env=env) as child:
            with (root / "events.jsonl").open("a") as log:
                print(
                    json.dumps(
                        dict(
                            pid=child.pid,
                            parent=os.getpid(),
                            time=time.time(),
                            cmd=list(map(str, cmd)),
                            cpu=cpu,
                        )
                    ),
                    file=log,
                    flush=True,
                )
            if child.wait():
                raise RuntimeError(cmd)

    for k, f in arms.items():
        out = root / k
        v = out / "validation_window"
        if not (out / "all_results.json").exists():
            cmd = [
                "train.py",
                DATA,
                items(k),
                out,
                "--device",
                "cuda",
                "--model",
                name,
                "--mode",
                read(f / "manifest.json")["mode"] if f else "id",
            ]
            if f:
                cmd.extend(["--semantic", f])
            call(cmd)
        if not (v / "all_results.json").exists():
            call(["windows.py", out], True)
        res = read(v / "all_results.json")
        assert (
            res["targets"] == 5063
            and res["two_class"] == 219
            and res["config"]["model"] == name
            and not res["config"]["test"]
        )
        if k != "id":
            save(v / "vs_id.json", compare(root / "id/validation_window", v))
        print(
            "DONE",
            k,
            res["epochs"],
            res["windowauclate_mean"],
            res["macro"],
            time.time(),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        preflight()
    else:
        lane(sys.argv[1])
