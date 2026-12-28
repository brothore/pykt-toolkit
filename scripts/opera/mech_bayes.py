"""Training-only semantic item response prior and causal posterior update."""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax, logit
from sklearn.metrics import roc_auc_score
from mech_run import D, REF, read, save, V, digest
from cross_stage import DATA, I, R
from cross_mechanism import windows
from train import sequences

ROOT = R / "mech3"
TITLES = {
    "base": "原始整题",
    "history": "历史项",
    "static": "加静态题目预测",
    "flat": "加等难度历史更新",
    "rasch": "加难度校正更新",
    "decay": "加近期难度校正更新",
}
EXTRA = [(a, "history") for a in ("static", "flat", "rasch", "decay")] + [
    ("flat", "static"),
    ("rasch", "flat"),
    ("decay", "rasch"),
]


def fit():
    p = V / "question_embeddings_overall.npy"
    assert digest(p) == read(V / "manifest.json")["sha256"]
    x = np.load(p).astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    t = sequences(DATA, I, "train_valid_sequences_quelevel.csv", 0, "train")
    students = {k: i for i, k in enumerate(sorted(set(u for u, _, _ in t)))}
    rows = [
        (students[u], q, y)
        for u, v, n in t
        for q, y, mask in v[:, 1:n].T.tolist()
        if mask
    ]
    uid, q, y = np.array(rows).T
    seen, ix = np.unique(q, return_inverse=True)
    a = x[seen].copy()
    d = x.shape[1]
    n = len(seen)

    def loss(w):
        b, h, j, u = w[0], w[1 : d + 1], w[d + 1 : d + n + 1], w[d + n + 1 :]
        z = b + (a @ h + j)[ix] + u[uid]
        error = expit(z) - y
        e = np.bincount(ix, weights=error, minlength=n)
        val = (np.logaddexp(0, z) - y * z).sum() + 0.5 * (h @ h + 2 * j @ j + u @ u)
        return val, np.r_[
            error.sum(),
            a.T @ e + h,
            e + 2 * j,
            np.bincount(uid, weights=error, minlength=len(u)) + u,
        ]

    w = np.zeros(d + n + len(students) + 1)
    w[0] = logit(y.mean())
    # Center using training items to keep the intercept identifiable for the flat control.
    center = a.mean(0)
    a -= center
    res = minimize(
        loss, w, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-10}
    )
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x
    scores = w[0] + (x - center) @ w[1 : d + 1]
    scores[seen] += w[d + 1 : d + n + 1]
    np.savez(ROOT / "fit.npz", weights=w, seen=seen, center=center, logits=scores)
    save(
        ROOT / "fit.json",
        dict(
            objective=float(res.fun),
            steps=int(res.nit),
            n=len(rows),
            uids=len(students),
            questions=n,
            train=digest(DATA / "train_valid_sequences_quelevel.csv"),
            semantic=digest(p),
            code=digest(Path(__file__)),
            fit=digest(ROOT / "fit.npz"),
        ),
    )
    return scores, w[0], students


def predict(z, y, b, arm):
    if arm == "static":
        return expit(z[1:])
    nodes, weights = np.polynomial.hermite.hermgauss(31)
    nodes *= np.sqrt(2.0)
    history = (b if arm == "flat" else z[:-1, None]) + nodes
    ll = y[:-1, None] * history - np.logaddexp(0, history)
    if arm == "decay":
        for j in range(1, len(ll)):
            ll[j] += 0.9 * ll[j - 1]
    else:
        ll = ll.cumsum(0)
    return (softmax(ll + np.log(weights), axis=1) * expit(z[1:, None] + nodes)).sum(1)


def metrics(data):
    flat = np.array([row for r in data.values() for row in r])
    _, y, p = flat.T
    student = {}
    single = []
    for u, r in data.items():
        _, a, b = zip(*r)
        if len(set(a)) == 2:
            student[u] = float(roc_auc_score(a, [round(t, 4) for t in b]))
        else:
            single.extend((v - s) ** 2 for v, s in zip(a, b))
    s = list(student.values())
    return dict(
        windowauclate_mean=float(roc_auc_score(y, [round(float(t), 4) for t in p])),
        auc=float(roc_auc_score(y, p)),
        acc=float(((p >= 0.5) == y).mean()),
        macro=float(np.mean(s)),
        std=float(np.std(s)),
        low=min(s),
        high=max(s),
        span=max(s) - min(s),
        single_brier=float(np.mean(single)),
        two_class=len(s),
        students=len(data),
        targets=len(p),
        single_class=len(data) - len(s),
        single_targets=len(single),
    ), student


def run():
    scores, b, users = fit()
    data, _ = windows()
    assert not set(users).intersection(u for u, _, _ in data)
    for k in list(TITLES)[2:]:
        post = {}
        for u, t, n in data:
            q, y, m = t[:, :n].numpy()
            est = predict(scores[q], y, b, k)
            post.setdefault(u, []).extend(
                (int(q[j]), int(y[j]), float(est[j - 1])) for j in range(1, n) if m[j]
            )
        save(ROOT / (k + ".json"), post)
        save(ROOT / (k + "-metrics.json"), metrics(post)[0])
        for name in REF:
            src = D / name / "history"
            v = src / "validation_window"
            dst = ROOT / name / k
            dst.mkdir(parents=True, exist_ok=True)
            if not (dst / "best.pt").exists():
                (dst / "best.pt").symlink_to(src / "best.pt")
            o = dst / "validation_window"
            o.mkdir(exist_ok=True)
            if (o / "all_results.json").exists():
                raise FileExistsError(o)
            ref = read(v / "predictions.json")
            assert ref.keys() == post.keys()
            for u in ref:
                assert [tuple(t[:2]) for t in ref[u]] == [t[:2] for t in post[u]]
            pred = {
                u: [(q, y, 0.5 * (p + a[2])) for (q, y, p), a in zip(post[u], ref[u])]
                for u in ref
            }
            changes, s = metrics(pred)
            base = read(v / "all_results.json")
            base["config"].update(
                out=str(dst),
                intervention=k,
                mixture_weight=0.5,
                prior=digest(ROOT / "fit.npz"),
                parent=str(src),
            )
            base.update(changes)
            save(o / "scores.json", s)
            save(o / "predictions.json", pred)
            save(o / "all_results.json", base)
            print(
                k,
                name,
                changes["windowauclate_mean"],
                changes["macro"],
                changes["std"],
                flush=True,
            )


def report(name):
    from mech_report import run as summarize

    p = ROOT / name / "history"
    if not p.exists():
        p.symlink_to(D / name / "history")
    summarize(name, ROOT, list(TITLES)[1:], REF[name], EXTRA, TITLES)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        run()
