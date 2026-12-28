"""Create matched semantic initializations or message-passing graphs without student data."""

from pathlib import Path
import numpy as np
from option_vectors import D, V, FILE, digest, read, write

A = ("half", "role", "swap")
B = ("stem", "option", "random")


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def knn(x):
    assert np.isfinite(x).all()
    out = np.empty((len(x), 4), np.int64)
    for start in range(0, len(x), 256):
        ix = np.arange(start, min(len(x), start + 256))
        sim = x[ix] @ x.T
        sim[np.arange(len(ix)), ix] = -np.inf
        out[ix] = np.argsort(-sim, kind="stable")[:, :4]
    return out


def blend(stem, choices, idx):
    return (
        0.5 * stem
        + 0.25 * choices[idx]
        + 0.25 * np.delete(choices, idx, axis=0).mean(0)
    )


def create():
    rec = read(D / "records.json")
    meta = read(V / "manifest.json")
    assert digest(V / FILE) == meta["sha256"]
    assert digest(D / "components.npy") == read(D / "components.json")["sha256"]
    vec = np.load(D / "components.npy", mmap_mode="r")
    base = np.load(V / FILE)
    keep = np.flatnonzero(base.any(1))
    assert [row[0] for row in rec] == keep.tolist()
    arrays = {k: np.zeros_like(base) for k in A}
    stem, good, bad = [], [], []
    cursor = 0
    rng = np.random.default_rng(713)
    for i, answer, lines in rec:
        x = vec[cursor : cursor + len(lines)]
        cursor += len(x)
        j = answer - 1
        wrong = np.delete(x[1:], j, axis=0)
        other = rng.choice(np.delete(np.arange(len(x) - 1), j))
        stem.append(x[0])
        good.append(x[answer])
        bad.append(wrong.mean(0))
        arrays["half"][i] = 0.5 * (x[0] + x[1:].mean(0))
        arrays["role"][i] = blend(x[0], x[1:], j)
        arrays["swap"][i] = blend(x[0], x[1:], other)
    assert cursor == len(vec)

    def store(k, v, links=None):
        d = D / k
        d.mkdir(exist_ok=True)
        (d / "data").mkdir(exist_ok=True)
        np.save(d / FILE, v)
        write(d / "data/no_q.json", read(V / "data/no_q.json"))
        m = dict(
            meta,
            sha256=digest(d / FILE),
            qa="Flash exploratory AB1 " + k,
            source=meta["sha256"],
            code=digest(Path(__file__)),
        )
        if links is not None:
            a = np.full((len(base), 4), -1, dtype=np.int64)
            a[keep] = keep[links]
            np.save(d / "neighbors.npy", a)
            m["graph"] = digest(d / "neighbors.npy")
        write(d / "manifest.json", m)

    for k, v in arrays.items():
        v = unit(v) * np.linalg.norm(base, axis=1, keepdims=True)
        assert np.allclose(
            np.linalg.norm(v, axis=1), np.linalg.norm(base, axis=1), rtol=1e-5
        )
        store(k, v)
    s = knn(unit(np.stack(stem)))
    o = knn(np.concatenate([unit(np.stack(good)), unit(np.stack(bad))], axis=1))
    perm = rng.permutation(len(keep))
    random = perm[o[np.argsort(perm)]]
    assert np.array_equal(
        np.sort(np.bincount(o.ravel(), minlength=len(o))),
        np.sort(np.bincount(random.ravel(), minlength=len(o))),
    )
    for k, links in zip(B, [s, o, random]):
        store(k, base, links)
    write(
        D / "neighbors.json",
        dict(
            overlap=float((o[:, :, None] == s[:, None, :]).any(-1).mean()),
            mean_options=(cursor - len(keep)) / len(keep),
        ),
    )


if __name__ == "__main__":
    create()
