"""Raw-option Qwen tables and topology-only instruction contrast."""

import numpy as np
from pathlib import Path
from qoption_vectors import D, V, I, FILE, digest, read, write
from option_tables import unit, knn, blend


def matrix(path):
    meta = read(path / "manifest.json")
    assert meta["map_hash"] == digest(I / "map.json") and meta["items_hash"] == digest(
        I / "items.json"
    )
    assert meta["sha256"] == digest(path / FILE) and meta["coverage"] == 1
    return np.load(path / FILE)


def create():
    meta = read(V / "manifest.json")
    base = matrix(V)
    stem = unit(matrix(V.parent / "plain-stem"))
    guide = matrix(V.parent / "guide-all")
    info = read(D / "components.json")
    assert (
        digest(D / "components.npy") == info["sha256"]
        and digest(D / "records.json") == info["records"]
    )
    x = np.load(D / "components.npy", mmap_mode="r")
    rng = np.random.default_rng(713)
    arrays = {k: np.zeros_like(base) for k in ("half", "role", "swap")}
    start = 0
    for i, j, ls in read(D / "records.json"):
        options = x[start : start + len(ls)]
        start += len(ls)
        arrays["half"][i] = (stem[i] + options.sum(0)) / (1 + len(ls))
        arrays["role"][i] = blend(stem[i], options, j)
        arrays["swap"][i] = blend(
            stem[i], options, rng.choice(np.delete(np.arange(len(ls)), j))
        )
    assert start == len(x)

    def store(k, v, graph=None):
        d = D / k
        (d / "data").mkdir(parents=True, exist_ok=True)
        assert np.allclose(
            np.linalg.norm(v, axis=1), np.linalg.norm(base, axis=1), rtol=1e-5
        )
        np.save(d / FILE, v)
        m = dict(
            meta,
            sha256=digest(d / FILE),
            qa="direct Qwen AB1 " + k,
            source=meta["sha256"],
            code=digest(Path(__file__)),
            component=info["sha256"],
        )
        if graph is not None:
            np.save(d / "neighbors.npy", graph)
            m["graph"] = digest(d / "neighbors.npy")
        write(d / "data/no_q.json", [])
        write(d / "manifest.json", m)

    for k, v in arrays.items():
        store(k, unit(v) * np.linalg.norm(base, axis=1, keepdims=True))
    plain = knn(unit(base))
    instructed = knn(unit(guide))
    perm = rng.permutation(len(base))
    random = perm[instructed[np.argsort(perm)]]
    for k, g in zip(("stem", "option", "random"), (plain, instructed, random)):
        store(k, base, g)
    write(
        D / "neighbors.json",
        dict(
            overlap=float((plain[:, :, None] == instructed[:, None, :]).any(-1).mean())
        ),
    )


if __name__ == "__main__":
    create()
