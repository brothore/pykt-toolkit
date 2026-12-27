"""Offline audit of the fixed Flash 300 and original pilot4, no API calls."""

import csv
import hashlib
import json
import random
from collections import Counter

from audit_pilot import warnings_for
from explain import sample, validate
from flash_trial import OUT, ROOT, charges, read, request_for, write


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_attempts(m, q, rows):
    d = OUT / m["alias"]
    assert digest(d / "request.json") == m["sha256"]
    assert read(d / "request.json") == request_for(q, int(d.name[1:]))
    valid = None
    attempts = sorted(d.glob("[012]"))
    for i, a in enumerate(attempts):
        assert (
            not valid and a.name == str(i) and digest(a / "request.json") == m["sha256"]
        )
        r = read(a / "result.json")
        raw = read(a / "response.bin")
        http = read(a / "http.json")
        assert raw == read(a / "response.json") and http["status"] == 200
        u = raw["usage"]
        assert u == r["usage"] and charges(u) == r["cost_offpeak_units"]
        hit = u["prompt_cache_hit_tokens"]
        miss = u["prompt_cache_miss_tokens"]
        assert hit + miss == u["prompt_tokens"] and raw["model"] == "deepseek-flash"
        rows.append(
            dict(
                **m,
                attempt=i + 1,
                response=raw["id"],
                date=http["headers"]["Date"],
                status=http["status"],
                seconds=round(http["utc"] - read(a / "started.json")["utc"], 4),
                hit=hit,
                miss=miss,
                output=u["completion_tokens"],
                reasoning=u["completion_tokens_details"]["reasoning_tokens"],
                cost_units=charges(u),
                yuan=f"{charges(u) / 1e8:.8f}",
                valid=r["valid"],
                error=r.get("error", ""),
            )
        )
        if r["valid"]:
            valid = read(a / "parsed.json")
            assert valid == json.loads(raw["choices"][0]["message"]["content"])
            validate(dict(q, qid=d.name), valid)
    assert valid or len(attempts) == 3
    return valid, len(attempts)


def main():
    pilot = ROOT / "pilot4"
    hashes = read(pilot / "output_hashes.json")
    rows = []
    pairs = {}
    counts = {}
    cases = {}
    for m, (folder, q) in zip(
        read(OUT / "manifest.json"), sample(ROOT / "v4/items", 100), strict=True
    ):
        g = m["grade"]
        name = m["alias"]
        k = f"{g}/{q['id']}"
        assert g == folder.parent.name and q["id"] == m["index"]
        flash, n = audit_attempts(m, q, rows)
        local = None
        first = False
        if k in hashes:
            p = folder / f"{q['id']}.json"
            assert digest(p) == hashes[k]
            rec = read(p)
            local = rec["output"]
            validate(q, local)
            local["jy_question_id"] = name
            first = rec["attempt"] == 0
        f = warnings_for(flash) if flash else []
        l = warnings_for(local) if local else []
        both = bool(flash and local)
        for group in (g, "all"):
            c = counts.setdefault(group, Counter())
            c.update(
                dict(
                    total=1,
                    flash=int(bool(flash)),
                    qwen=int(bool(local)),
                    paired=int(both),
                    flash_first=int(n == 1),
                    qwen_first=int(first),
                    flash_warn=int(bool(f)),
                    qwen_warn=int(bool(l)),
                    paired_flash_warn=int(both and bool(f)),
                    paired_qwen_warn=int(both and bool(l)),
                    both_warn=int(bool(both and f and l)),
                )
            )
        pairs[name] = dict(
            grade=g,
            flash=flash,
            qwen=local if not m["masked"] else None,
            masked=m["masked"],
            flash_flags=f,
            qwen_flags=l,
        )
        if both and not m["masked"]:
            cases[name] = dict(stem=q["stem"], options=q["options"], answer=q["answer"])
    assert (
        len(hashes) == counts["all"]["qwen"] == 295 and counts["all"]["qwen_warn"] == 17
    )
    assert (
        len(rows)
        == len(set(x["response"] for x in rows))
        == len(list(OUT.glob("P*/*/started.json")))
    )
    with (OUT / "ledger.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    write(OUT / "pairs.json", pairs)
    for g, c in counts.items():
        part = [x for x in rows if g == "all" or x["grade"] == g]
        c["calls"] = len(part)
        for field in ["hit", "miss", "output", "reasoning", "cost_units"]:
            c[field] = sum(x[field] for x in part)
        c["yuan"] = c["cost_units"] / 1e8
    print(counts)
    write(OUT / "stats.json", counts)
    rng = random.Random(20261226)
    key = {}
    blind = {}
    for g in ("3", "45", "7"):
        for name in rng.sample([a for a in cases if pairs[a]["grade"] == g], 4):
            a, b = rng.sample(["flash", "qwen"], 2)
            key[name] = dict(A=a, B=b)
            blind[name] = dict(**cases[name], A=pairs[name][a], B=pairs[name][b])
    write(OUT / "blind.json", blind)
    write(OUT / "key.json", key)


if __name__ == "__main__":
    main()
