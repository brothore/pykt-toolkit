"""Offline diagnostics and verified backup for the completed 300-case pilot."""

import csv
import hashlib
import re
import zipfile
from collections import Counter

from jsonschema import Draft202012Validator

from explain import sample, schema
from flash_trial import OUT, ROOT, read, write


def diagnostics():
    details = {}
    size = {}
    for m, (folder, q) in zip(
        read(OUT / "manifest.json"), sample(ROOT / "v4/items", 100), strict=True
    ):
        a = m["alias"]
        validator = Draft202012Validator(schema(dict(q, qid=a)))
        for p in sorted((OUT / a).glob("*/parsed.json")):
            issues = [
                dict(path=e.json_path, rule=e.validator, message=e.message[:150])
                for e in validator.iter_errors(read(p))
            ]
            if issues:
                details[f"{a}/{p.parent.name}"] = issues
    write(OUT / "schema_errors.json", details)
    stats = read(OUT / "stats.json")
    for g in ("3", "45", "7"):
        size[g] = sum(
            not x.get("invalid", False) for x in read(ROOT / f"v4/items/{g}/items.json")
        )
    totals = {g: round(n * stats[g]["yuan"] / 100, 8) for g, n in size.items()}
    key = read(OUT / "key.json")
    with (OUT / "review.csv").open() as f:
        votes = {
            r["alias"]: key[r["alias"]].get(r["preferred"], "tie")
            for r in csv.DictReader(f)
        }
    assert votes.keys() == key.keys()
    write(
        OUT / "review_results.json", dict(votes=votes, counts=Counter(votes.values()))
    )
    write(
        OUT / "pricing.json",
        dict(
            source="https://api-docs.deepseek.com/zh-cn/quick_start/pricing/",
            date="2026-12-26",
            model="DeepSeek-V4.1-Flash-1214",
            offpeak_CNY_per_million=dict(hit=0.02, miss=1, output=4),
            peak_multiplier=2,
            items=size,
            projected_offpeak_CNY=totals,
        ),
    )
    print(
        Counter(
            tuple(sorted({e["rule"] for e in v}))
            for k, v in details.items()
            if k.endswith("/2")
        )
    )
    print(totals)


def archive():
    files = sorted(
        p
        for p in OUT.rglob("*")
        if p.is_file() and p.name not in {"lock", "SHA256SUMS"}
    )
    lines = []
    for p in files:
        b = p.read_bytes()
        if p.name.startswith(".env") or re.search(
            rb"sk-[a-zA-Z0-9_-]{24,}|Bearer [a-zA-Z0-9_-]{24,}", b
        ):
            raise ValueError(p)
        lines.append(f"{hashlib.sha256(b).hexdigest()}  {p.relative_to(OUT)}\n")
    sums = OUT / "SHA256SUMS"
    write(sums, "".join(lines).encode())
    dest = ROOT / "OPERA-Flash300.zip"
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for p in files + [sums]:
            z.write(p, str(p.relative_to(OUT)))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for line in lines:
            h, path = line.rstrip().split("  ", 1)
            assert hashlib.sha256(z.read(path)).hexdigest() == h
    print(len(files), dest.stat().st_size)


if __name__ == "__main__":
    diagnostics()
    archive()
