"""Question-level pyKT splits. Validation selects weights, test is opt-in."""

import argparse
import json
import random
import signal
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from explain import save
from model import Opera, Questions
from prepare import digest, rows


def sequences(src, items, file, fold, role):
    lookup = json.loads((items / "map.json").read_text())
    ids = json.loads((src / "keyid2idx.json").read_text())
    user = {str(v): k for k, v in ids["uid"].items()}
    raw = {v: k for k, v in ids["questions"].items()}
    result = []
    for row in rows(src / file):
        if role != "test" and (int(row["fold"]) == fold) != (role == "valid"):
            continue
        q = [
            lookup["_".join(raw[int(j)] for j in k.split("_"))] if k != "-1" else 0
            for k in row["questions"].split(",")
        ]
        y = list(map(int, row["responses"].split(",")))
        mask = [int(v == "1") for v in row["selectmasks"].split(",")]
        if len(q) != 200 or len(y) != 200 or len(mask) != 200:
            raise ValueError("sequence length")
        result.append(
            (
                user[row["uid"]],
                torch.tensor([q, [max(0, i) for i in y], mask]),
                sum(i >= 0 for i in y),
            )
        )
    return result


def batches(data, batch, device, shuffle=False):
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    for start in range(0, len(order), batch):
        chunk = [data[i] for i in order[start : start + batch]]
        t = torch.stack([r[1] for r in chunk])[:, :, : max(r[2] for r in chunk)].to(
            device
        )
        yield [r[0] for r in chunk], t[:, 0], t[:, 1], t[:, 2, 1:].bool()


@torch.no_grad()
def evaluate(model, data, batch, device, details=False):
    model.eval()
    records = defaultdict(list)
    for users, q, r, m in batches(data, batch, device):
        p = model(q, r).sigmoid()
        values = torch.stack([q[:, 1:], r[:, 1:], p], -1)[m].cpu().tolist()
        for i, (qid, y, s) in zip(m.nonzero()[:, 0].tolist(), values):
            records[users[i]].append((int(qid), int(y), s))
    _, y, s = np.array([x for lst in records.values() for x in lst]).T
    result = {
        "auc": float(roc_auc_score(y, s)),
        "acc": float(((s >= 0.5) == y).mean()),
        "targets": len(y),
    }
    if details:
        scores = {}
        single = []
        for u, lst in records.items():
            _, labels, pred = zip(*lst)
            if len(set(labels)) == 2:
                scores[u] = float(roc_auc_score(labels, [round(t, 4) for t in pred]))
            else:
                single.extend((a - b) ** 2 for a, b in zip(labels, pred))
        result.update(
            windowauclate_mean=float(roc_auc_score(y, [round(float(x), 4) for x in s])),
            students=len(records),
            two_class=len(scores),
            single_class=len(records) - len(scores),
            single_targets=len(single),
            single_brier=float(np.mean(single)) if single else None,
        )
        if scores:
            vals = list(scores.values())
            result.update(
                macro=float(np.mean(vals)),
                std=float(np.std(vals)),
                span=float(np.ptp(vals)),
                low=min(vals),
                high=max(vals),
            )
    return result, records


def check_window(src, items, preds):
    ids = json.loads((src / "keyid2idx.json").read_text())
    users = {str(v): k for k, v in ids["uid"].items()}
    raw = {v: k for k, v in ids["questions"].items()}
    mapping = json.loads((items / "map.json").read_text())
    expected = set()
    for row in rows(src / "test_quelevel.csv"):
        uid = users[row["uid"]]
        expected.add(uid)
        qs = [
            mapping["_".join(raw[int(j)] for j in x.split("_"))]
            for x in row["questions"].split(",")
        ]
        if list(zip(qs[1:], map(int, row["responses"].split(",")[1:]))) != [
            (q, y) for q, y, _ in preds[uid]
        ]:
            raise ValueError("window alignment")
    if expected != set(preds):
        raise ValueError("UID mismatch")


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "all_results.json").exists():
        raise FileExistsError(out)
    device = torch.device(a.device)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True)
    table = Questions(a.items, a.semantic, a.mode, a.hidden, a.freeze)
    torch.manual_seed(
        a.seed + 1
    )  # match backbone and head initialization across variants
    factory = Opera
    if getattr(a, "variant", None):
        from functools import partial
        from mech_model import Mechanism

        factory = partial(Mechanism, variant=a.variant)
    model = factory(
        table,
        a.model,
        a.hidden,
        a.dropout,
        a.fusion,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    file = "train_valid_sequences_quelevel.csv"
    train, valid = [
        sequences(a.src, a.items, file, a.fold, r) for r in ["train", "valid"]
    ]
    if not train or not valid or {r[0] for r in train} & {r[0] for r in valid}:
        raise ValueError("split")
    cfg = json.loads(json.dumps(vars(a), default=str))
    files = [
        a.src / file,
        a.src / "keyid2idx.json",
        a.items / "map.json",
        a.items / "items.json",
        Path(__file__),
        Path(__file__).with_name("model.py"),
    ]
    if getattr(a, "variant", None):
        files.append(Path(__file__).with_name("mech_model.py"))
    if a.semantic:
        files.append(a.semantic / "manifest.json")
    cfg["hashes"] = {str(p): digest(p) for p in files}
    last = out / "last.pt"
    best, at, start = -1, 0, 1
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["cfg"] != cfg:
            raise ValueError("resume identity mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        random.setstate(saved["random"])
        np.random.set_state(saved["np"])
        torch.set_rng_state(saved["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda"])
        best, at, start = saved["best"], saved["at"], saved["epoch"] + 1
        del saved
    stop = []
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, lambda *_: stop.append(True))
    epoch = start - 1
    for i in range(start, a.epochs + 1):
        if epoch - at >= 10:
            break
        model.train()
        for _, q, r, m in batches(train, a.batch, device, True):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(q, r)[m], r[:, 1:][m].float()
            )
            loss.backward()
            opt.step()
        metrics, _ = evaluate(model, valid, a.batch, device)
        if metrics["auc"] > best + 0.001:
            best, at = metrics["auc"], i
            checkpoint(out / "best.pt", model.state_dict())
        epoch = i
        checkpoint(
            last,
            {
                "cfg": cfg,
                "epoch": i,
                "at": at,
                "best": best,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "random": random.getstate(),
                "np": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            },
        )
        print(i, metrics, flush=True)
        if stop:
            raise SystemExit(75)
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=device, weights_only=True)
    )
    result = {
        "config": cfg,
        "epochs": epoch,
        "best_epoch": at,
        "validauc": best,
        "split": "validation",
    }
    result["validation"], _ = evaluate(model, valid, a.batch, device)
    if a.test:
        data = sequences(
            a.src, a.items, "test_window_sequences_quelevel.csv", a.fold, "test"
        )
        if {x[0] for x in data} & {x[0] for x in train + valid}:
            raise ValueError("test leakage")
        metrics, preds = evaluate(model, data, a.batch, device, True)
        check_window(a.src, a.items, preds)
        result.update(metrics, split="test_window")
        save(out / "predictions.json", preds)
    save(out / "all_results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["src", "items", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--semantic", type=Path)
    p.add_argument("--variant", default=argparse.SUPPRESS)
    p.add_argument(
        "--model", choices=["dkt", "dkvmn", "sakt", "akt", "simplekt"], default="dkt"
    )
    p.add_argument("--mode", choices=["id", "text", "full"], required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--fusion", choices=["add", "concat"], default="concat")
    p.add_argument("--device", default="cpu")
    for name, v in {
        "lr": 0.001,
        "hidden": 64,
        "batch": 64,
        "seed": 42,
        "fold": 0,
        "dropout": 0.2,
        "epochs": 200,
    }.items():
        p.add_argument("--" + name, type=type(v), default=v)
    run(p.parse_args())
