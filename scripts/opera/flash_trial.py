"""Bounded Flash generation for the fixed V4 pilot. No authentication data in artifacts."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from explain import prompt, sample, unique, validate

ROOT = Path("/data/opera-review")
OUT = ROOT / "flash300"
URL = "https://api.deepseek.com/chat/completions"
MAX = 4096
LIMIT = 500_000_000  # units of 1e-8 RMB
RESERVE = (4096 * 2 + MAX * 8) * 100
LOCK = threading.Lock()
STOP = threading.Event()


def write(path, data):
    b = (
        data
        if isinstance(data, bytes)
        else json.dumps(data, ensure_ascii=False, indent=2).encode()
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(p):
    return json.loads(p.read_text())


def request_for(q, i):
    item = {k: q[k] for k in ("stem", "options", "answer", "kcs", "language")}
    item["qid"] = f"P{i:03d}"
    if "身份证" in item["stem"]:
        item["stem"] = re.sub(
            r"\d{18}", lambda m: "*" * 16 + m[0][16] + "*", item["stem"]
        )
        item["stem"] = item["stem"].replace("李老师", "某老师")
    text = prompt(item)
    if (
        len(text.encode()) > 3500
        or q["qid"] in text
        or re.search(r"https?://|@|\d{11}|[0-9a-f]{24}", text)
    ):
        raise ValueError("payload review needed")
    return dict(
        model="deepseek-flash",
        messages=[dict(role="user", content=text)],
        temperature=0.1,
        top_p=1.0,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        max_tokens=MAX,
        stream=False,
    )


def charges(usage):
    total = usage["prompt_tokens"]
    hit = usage.get("prompt_cache_hit_tokens", 0)
    output = usage["completion_tokens"]
    if not 0 <= hit <= total <= 4096 or not 0 <= output <= MAX:
        raise ValueError("usage out of bounds")
    return 2 * hit + 100 * (total - hit) + 400 * output


def get_key():
    for line in Path("/root/.dsh/.env").read_text().splitlines():
        m = re.fullmatch(
            r"(?:export\s+)?DEEPSEEK_API_KEY\s*=\s*([^\s#]+)(?:\s+#.*)?", line.strip()
        )
        if m:
            return m[1].strip(chr(34) + chr(39))
    raise RuntimeError("configuration unavailable")


def reserve(path):
    with LOCK:
        if STOP.is_set():
            raise RuntimeError("paused")
        if sum(budget.values()) + RESERVE > LIMIT:
            STOP.set()
            raise RuntimeError("budget exhausted")
        path.mkdir()
        budget[str(path)] = RESERVE
        write(path / "started.json", dict(utc=time.time(), reserve=RESERVE))


def run(job):
    i, d, q = job
    for n in range(3):
        a = d / str(n)
        if (a / "result.json").exists():
            if read(a / "result.json")["valid"]:
                return True
            continue
        if not a.exists():
            reserve(a)
            write(a / "request.json", read(d / "request.json"))
            try:
                resp = requests.post(
                    URL,
                    headers={"Authorization": "Bearer " + key},
                    json=read(a / "request.json"),
                    timeout=(15, 180),
                    allow_redirects=False,
                )
                write(a / "response.bin", resp.content)
                write(
                    a / "http.json",
                    dict(
                        status=resp.status_code,
                        utc=time.time(),
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower()
                            in (
                                "date",
                                "content-type",
                                "x-request-id",
                                "x-ds-trace-id",
                                "retry-after",
                            )
                        },
                    ),
                )
            except requests.RequestException as e:
                STOP.set()
                write(
                    a / "transport.json", dict(error=type(e).__name__, utc=time.time())
                )
                raise RuntimeError("unknown charge, retained reservation") from None
        if not (a / "http.json").exists():
            raise RuntimeError("unsettled request")
        code = read(a / "http.json")["status"]
        if code != 200:
            STOP.set()
            raise RuntimeError("HTTP " + str(code))
        raw = json.loads((a / "response.bin").read_bytes())
        write(a / "response.json", raw)
        usage = raw["usage"]
        cost = charges(usage)
        result = dict(
            utc=time.time(),
            usage=usage,
            model=raw["model"],
            cost_offpeak_units=cost,
            valid=False,
        )
        try:
            answer = raw["choices"][0]
            if answer["finish_reason"] != "stop":
                raise ValueError(answer["finish_reason"])
            y = json.loads(answer["message"]["content"], object_pairs_hook=unique)
            write(a / "parsed.json", y)
            validate(dict(q, qid=f"P{i:03d}"), y)
            result["valid"] = True
        except (ValueError, TypeError, KeyError) as e:
            result["error"] = str(e)
        write(a / "result.json", result)
        with LOCK:
            budget[str(a)] = cost * 2  # settle conservatively at peak rate
            print(
                i,
                n,
                raw["model"],
                result["valid"],
                cost / 1e8,
                round(sum(budget.values()) / 1e8, 5),
                flush=True,
            )
        if result["valid"]:
            return True
    return False


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, choices=(0, 3, 300), default=0)
    p.add_argument("--workers", type=int, choices=range(1, 25), default=12)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    mutex = (OUT / "lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stamp = str(time.time_ns())
    src = OUT / "sources" / stamp
    src.mkdir(parents=True)
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(f, src / f.name)
    jobs = []
    manifest = []
    budget = {}
    for i, (folder, q) in enumerate(sample(ROOT / "v4/items", 100), 1):
        d = OUT / f"P{i:03d}"
        d.mkdir(exist_ok=True)
        body = request_for(q, i)
        req = d / "request.json"
        if req.exists() and read(req) != body:
            raise ValueError("input changed")
        if not req.exists():
            write(req, body)
        manifest.append(
            dict(
                alias=d.name,
                grade=folder.parent.name,
                index=q["id"],
                masked="身份证" in q["stem"],
                sha256=hashlib.sha256(req.read_bytes()).hexdigest(),
            )
        )
        for a in d.glob("[012]"):
            r = a / "result.json"
            budget[str(a)] = (
                2 * read(r)["cost_offpeak_units"] if r.exists() else RESERVE
            )
        jobs.append((i, d, q))
    if len(jobs) != 300:
        raise ValueError("sample size")
    if (OUT / "manifest.json").exists() and read(OUT / "manifest.json") != manifest:
        raise ValueError("manifest changed")
    write(OUT / "manifest.json", manifest)
    write(
        src / "run.json",
        dict(
            start=time.time(),
            pid=os.getpid(),
            endpoint=URL,
            limit=LIMIT,
            args=vars(args),
        ),
    )
    print(
        "prepared",
        len(jobs),
        "reserved or charged at peak",
        sum(budget.values()) / 1e8,
        flush=True,
    )
    if args.count:
        key = get_key()
        with ThreadPoolExecutor(args.workers) as pool:
            passed = sum(pool.map(run, jobs[: args.count]))
        write(src / "done.json", dict(end=time.time(), valid=passed))
        print("valid", passed, flush=True)
