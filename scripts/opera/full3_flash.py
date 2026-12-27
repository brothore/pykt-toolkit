"""Paid grade-3 generation. Immutable attempts, shared budget and manual hold for unknown charges."""

import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
import re
import sys
import threading
import time
from decimal import Decimal as D
from pathlib import Path

import requests
from explain import grammar, prompt, unique, validate
from flash_trial import read, write

F = Path("/data/opera-review/full3")
B = F / "flash/bank"
OR = F.parent / "or1"
API = "https://openrouter.ai/api/v1/"
KEY = Path("/dev/shm/opera-full3.env")
CAP = D("0.90")
RESERVE = D("0.001")
lock = threading.Lock()
stop = threading.Event()
spent = {}
template = read(OR / "runs/primas/P157/request.json")
assert template["model"] == "deepseek/deepseek-v4.1-flash-1214"
assert template["provider"] == dict(
    only=["primalabs/mxfp4"],
    max_price=dict(prompt=0.02, completion=0.1),
    require_parameters=True,
    allow_fallbacks=False,
    data_collection="deny",
)
assert template["max_tokens"] == 4096


def auth():
    return {"Authorization": "Bearer " + KEY.read_text().strip()}


def snapshot():
    r = requests.get(API + "key", headers=auth(), timeout=30, allow_redirects=False)
    r.raise_for_status()
    x = {k: r.json()["data"][k] for k in ["usage", "limit_remaining", "limit"]}
    write(F / "flash" / f"usage-{time.time_ns()}.json", x)
    return x


def sha(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def clean(s):
    # Retain date and gender digit only, removing location, sequence and check digits.
    s = re.sub(
        r"[0-9Xx*]{18}", lambda m: "******" + m[0][6:14] + "**" + m[0][16] + "*", s
    )
    return re.sub(r"[\u4e00-\u9fa5]老师", "某老师", s)


def request(q, alias):
    x = {k: q[k] for k in ("answer", "kcs", "options", "stem")}
    if "身份证" in q["stem"] or "火灾现场" in q["stem"] or re.search(r"\d{17}", str(x)):
        x.update(
            stem=clean(q["stem"]),
            options={k: clean(v) for k, v in q["options"].items()},
        )
    x.update(language="zh", qid=alias)
    msg = prompt(x)
    if re.search(r"https?://|@|\d{11}|[0-9a-f]{24}", msg) or q["qid"] in msg:
        return None
    req = dict(
        template,
        messages=[dict(role="user", content=msg)],
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="explanation", strict=True, schema=grammar(x)),
        ),
    )
    if len(json.dumps(req, ensure_ascii=False).encode()) > 24000:
        raise ValueError("oversized request")
    return req


def store(q, y, src):
    v = dict(y, jy_question_id=q["qid"])
    validate(q, v)
    path = B / "explanations" / f"{q['id']}.json"
    obj = dict(output=v, source=str(src), hash=sha(y))
    if path.exists():
        if read(path) != obj:
            raise ValueError("lineage changed")
    else:
        write(path, obj)


def prepare():
    old = {
        m["index"]: m["alias"]
        for m in read(F.parent / "flash300/manifest.json")
        if m["grade"] == "3"
    }
    jobs = []
    index = []
    skip = []
    used = []
    qs = read(B / "items.json")
    assert len(qs) == 9292
    for i, q in enumerate(qs):
        assert q["id"] == i
        alias = old.get(i, f"G{i:04d}")
        req = request(q, alias)
        index.append(dict(index=i, alias=alias, hash=sha(req)))
        if req is None:
            skip.append(i)
            continue
        src = OR / "runs/primas" / alias
        if (
            (src / "result.json").exists()
            and read(src / "result.json")["valid"]
            and req == read(src / "request.json")
        ):
            store(q, read(src / "parsed.json"), src)
            used.append(i)
        else:
            jobs.append((q, req))
    meta = dict(items_hash=sha(qs), index=index, skipped=skip, reused=used)
    path = F / "flash/plan.json"
    if path.exists() and read(path) != meta:
        raise ValueError("input changed")
    if not path.exists():
        write(path, meta)
    print("new", len(jobs), "reused", len(used), "privacy exclusions", skip, flush=True)
    return jobs


def progress():
    write(
        F / "flash/progress.json",
        dict(
            utc=time.time(),
            reserved_and_settled_usd=str(sum(spent.values())),
            attempts=len(spent),
            cap=str(CAP),
            paused=stop.is_set(),
        ),
    )


def work(job):
    q, req = job
    i = q["id"]
    for n in range(3):
        d = B / "attempts" / str(i) / str(n)
        if (d / "result.json").exists():
            if read(d / "request.json") != req:
                raise ValueError("request changed")
            if read(d / "result.json")["valid"]:
                store(q, read(d / "parsed.json"), d)
                return True
            continue
        with lock:
            if stop.is_set():
                return False
            if sum(spent.values()) + RESERVE > CAP:
                stop.set()
                progress()
                return False
            d.mkdir(parents=True)
            write(d / "request.json", req)
            write(
                d / "start.json",
                dict(time=time.time(), reserve=str(RESERVE), sha256=sha(req)),
            )
            spent[d] = RESERVE
        try:
            r = requests.post(
                API + "chat/completions",
                headers=auth(),
                json=req,
                timeout=(20, 180),
                allow_redirects=False,
            )
            write(d / "response.bin", r.content)
            write(
                d / "http.json",
                dict(
                    status=r.status_code,
                    end=time.time(),
                    headers={
                        k: v
                        for k, v in r.headers.items()
                        if k.lower()
                        in ("date", "x-request-id", "retry-after", "content-type")
                    },
                ),
            )
            raw = r.json()
            write(d / "response.json", raw)
            if (
                r.status_code in (429, 502, 503, 504)
                and not raw.get("usage")
                and not raw.get("id")
            ):
                # Retain full reservation for provider rejections until final reconciliation.
                write(
                    d / "result.json",
                    dict(valid=False, error="HTTP " + str(r.status_code), cost=None),
                )
                time.sleep(5 * (n + 1))
                continue
            r.raise_for_status()
            u = raw["usage"]
            cost = D(str(u["cost"]))
            if (
                not 0 <= cost <= RESERVE
                or raw["model"] != req["model"]
                or raw["provider"] != "PrimaLabs"
            ):
                raise ValueError("billing or route change")
            result = dict(
                id=raw["id"],
                provider=raw["provider"],
                usage=u,
                cost=str(cost),
                valid=False,
            )
            try:
                choice = raw["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ValueError(str(choice["finish_reason"]))
                y = json.loads(choice["message"]["content"], object_pairs_hook=unique)
                write(d / "parsed.json", y)
                alias = req["response_format"]["json_schema"]["schema"]["properties"][
                    "jy_question_id"
                ]["const"]
                validate(dict(q, qid=alias), y)
                result["valid"] = True
            except (KeyError, ValueError, TypeError) as ex:
                result["error"] = str(ex)[:400]
            write(d / "result.json", result)
            with lock:
                spent[d] = cost
                print(i, n, result["valid"], cost, flush=True)
                if len(spent) % 10 == 0:
                    progress()
            if result["valid"]:
                store(q, y, d)
                return True
        except BaseException as e:
            stop.set()
            write(d / "hold.json", dict(time=time.time(), error=type(e).__name__))
            raise
    return False


def main():
    mutex = (F / "flash/lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = prepare()
    if "--prepare" in sys.argv:
        return
    for f in (B / "attempts").glob("*/*"):
        if not (f / "result.json").exists():
            raise RuntimeError(f"unresolved {f}")
        spent[f] = D(read(f / "result.json")["cost"] or str(RESERVE))
    before = snapshot()
    if D(str(before["limit_remaining"])) < CAP - sum(spent.values()):
        raise ValueError("key balance")
    try:
        with cf.ThreadPoolExecutor(12) as pool:
            for j in range(0, len(jobs), 150):
                list(pool.map(work, jobs[j : j + 150]))
                progress()
                if stop.is_set():
                    raise RuntimeError("hold or cap")
                if j % 900 == 0:
                    x = snapshot()
                    if D(str(x["usage"])) - D(
                        str(read(F / "start-key.json")["usage"])
                    ) > sum(spent.values()) + D(".002"):
                        raise RuntimeError("account mismatch")
    finally:
        progress()
        snapshot()
    write(
        F / "flash/finished.json",
        dict(
            time=time.time(),
            valid=len(list((B / "explanations").glob("*.json"))),
            attempts=len(spent),
            reserved_and_settled_usd=str(sum(spent.values())),
        ),
    )


if __name__ == "__main__":
    main()
