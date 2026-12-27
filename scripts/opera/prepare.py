"""Reconcile both pyKT index spaces by raw UID and ordered responses."""

import csv
import hashlib
import json
import re
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def prepare(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    ids = json.loads((src / "keyid2idx.json").read_text())
    uid = {str(i): k for k, i in ids["uid"].items()}
    qmap = ids["questions"]
    inv = {v: k for k, v in qmap.items()}
    remap = {}
    seen = {}
    for split in ("train_valid", "test"):
        for r in rows(src / (split + "_quelevel.csv")):
            u = uid[r["uid"]]
            if u in seen:
                raise ValueError("duplicate student")
            qs = [
                "_".join(inv[int(j)] for j in x.split("_"))
                for x in r["questions"].split(",")
            ]
            for q in qs:
                remap.setdefault(q, len(remap))
            seen[u] = (r["fold"], qs, r["responses"])
    with (src / "data.txt").open() as f:
        for line in f:
            u = line.strip().split(",")[0]
            q, _, r, _, _ = [next(f).strip() for _ in range(5)]
            if u in seen and seen.pop(u)[1:] != (q.split(","), r):
                raise ValueError("raw order mismatch " + src.name)
    if seen:
        raise ValueError("unmatched UID")
    suffix = "_en" if src.name.endswith("3") else ""
    bank = {}
    for r in rows(next(src.glob("grade*csv"))):
        key = r["question_id"]
        if key not in remap:
            continue
        parts = re.split(r"(?m)^\s*([A-Z])\.\s*", r["question_format_raw" + suffix])
        opts = dict(zip(parts[1::2], map(str.strip, parts[2::2])))
        kcs = list(
            dict.fromkeys(
                x.strip() for x in re.split("####|_", r["kc" + suffix]) if x.strip()
            )
        )
        obj = {
            "id": remap[key],
            "qid": key,
            "stem": r["question" + suffix].strip(),
            "options": opts,
            "answer": r["correct_answer"].strip(),
            "kcs": kcs,
        }
        if (
            not obj["stem"]
            or not kcs
            or len(opts) < 2
            or len(opts) * 2 + 1 != len(parts)
            or not all(opts.values())
            or obj["answer"] not in opts
        ):
            obj["invalid"] = True
        if bank.setdefault(key, obj) != obj:
            raise ValueError("conflicting metadata " + key)
    if set(bank) != set(remap):
        raise ValueError("question missing")
    (dst / "items.json").write_text(
        json.dumps([bank[k] for k in remap], ensure_ascii=False)
    )
    (dst / "map.json").write_text(json.dumps(remap))
    print(
        src.name,
        len(bank),
        sum("invalid" in v for v in bank.values()),
        digest(dst / "map.json"),
    )


if __name__ == "__main__":
    import sys

    for grade, folder in [("3", "3"), ("5", "45"), ("7", "7")]:
        prepare(
            Path(sys.argv[1]) / ("jiuzhang_grade" + grade), Path(sys.argv[2]) / folder
        )
