"""Build a separate Chinese-source arm without changing pilot membership."""

import json
import re
import shutil
from collections import Counter
from pathlib import Path

from explain import sample, save
from prepare import rows


def build(root, raw, dest):
    old = root / "items"
    new = dest / "items"
    if new.exists():
        raise FileExistsError(new)
    ids = {g: [] for g in ["3", "45", "7"]}
    for directory, q in sample(old, 100):
        ids[directory.parent.name].append(q["id"])
    for g in ids:
        folder = new / g
        folder.mkdir(parents=True)
        shutil.copyfile(old / g / "map.json", folder / "map.json")
        if g != "3":
            shutil.copyfile(old / g / "items.json", folder / "items.json")
    mapping = json.loads((old / "3/map.json").read_text())
    items = {}
    mismatches = set()
    counts = Counter()
    for row in rows(raw):
        key = row["question_id"]
        if key not in mapping:
            continue
        i = mapping[key]
        parts = re.split(r"(?m)^\s*([A-Z])\.\s*", row["question_format_raw"])
        labels = parts[1::2]
        if labels != re.findall(r"(?m)^\s*([A-Z])\.\s*", row["question_format_raw_en"]):
            mismatches.add(i)
        opts = dict(zip(labels, map(str.strip, parts[2::2])))
        kcs = list(dict.fromkeys(k.strip() for k in row["kc"].split("_") if k.strip()))
        q = {
            "id": i,
            "qid": key,
            "stem": row["question"].strip(),
            "options": opts,
            "answer": row["correct_answer"].strip(),
            "kcs": kcs,
        }
        if not (
            q["stem"]
            and kcs
            and len(opts) >= 2
            and len(labels) == len(opts)
            and all(opts.values())
            and q["answer"] in opts
        ):
            q["invalid"] = True
        if items.setdefault(i, q) != q:
            raise ValueError("conflicting metadata")
    ordered = [items[i] for i in range(len(mapping))]
    counts.update(len(q["options"]) for q in ordered)
    save(new / "3/items.json", ordered)
    save(new / "3/language.json", "zh")
    save(new / "pilot_ids.json", ids)
    report = {
        "mismatch_ids": sorted(mismatches),
        "affected_sample": sorted(mismatches.intersection(ids["3"])),
        "invalid": sum(bool(q.get("invalid")) for q in ordered),
        "counts": counts,
    }
    save(dest / "alignment.json", report)
    print(len(mismatches), report["affected_sample"], report["invalid"], counts)


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
