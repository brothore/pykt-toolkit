"""Serve only the verified local GGUF. Record throughput before scaling."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

from explain import sample, save, validate

root = Path(sys.argv[1]).resolve()
out = root / sys.argv[2]
items = root / "items"
n = int(sys.argv[3])
weights = root / "models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf"
cmd = [
    str(root / "build/bin/llama-server"),
    "-m",
    str(weights),
    "--host",
    "127.0.0.1",
    "--port",
    "18537",
    "--load-mode",
    "none",
    "-ngl",
    "99",
    "-c",
    "49152",
    "-np",
    "8",
    "-t",
    "5",
    "-tb",
    "5",
    "-b",
    "1024",
    "-ub",
    "512",
    "--cache-ram",
    "0",
    "--no-webui",
    "--jinja",
    "--chat-template-kwargs",
    '{"enable_thinking":false}',
    "--alias",
    "opera",
    "--reasoning-budget",
    "0",
]
repair = sys.argv[4:] == ["--review"]
if repair:
    cmd[cmd.index("--reasoning-budget") + 1] = "1250"
    cmd[cmd.index("--chat-template-kwargs") + 1] = '{"enable_thinking":true}'
print(cmd, flush=True)


def stop(*_):
    raise SystemExit(75)


signal.signal(signal.SIGTERM, stop)
with (out / "server.log").open("a") as f:
    server = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError("server failed")
            try:
                if requests.get("http://127.0.0.1:18537/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("startup")
        import os

        with weights.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        start = time.monotonic()
        if sys.argv[4:] == ["--full3"]:
            subprocess.run([sys.executable, "-u", "full3_local.py", str(out / "bank")], check=True)
            sys.exit(0)
        if repair:
            subprocess.run(
                [sys.executable, "retry_pilot.py", str(root), str(out)], check=True
            )
            sys.exit(0)
        jobs = sample(items, n)
        prior = sum((d / f"{q['id']}.json").exists() for d, q in jobs)
        run = subprocess.run(
            [
                sys.executable,
                "-u",
                "explain.py",
                str(items),
                "--count",
                str(n),
                "--workers",
                "8",
            ],
            check=False,
        )
        elapsed = time.monotonic() - start
        valid = 0
        tokens = 0
        for folder, q in jobs:
            p = folder / f"{q['id']}.json"
            if p.exists():
                result = json.loads(p.read_text())
                validate(q, result["output"])
                valid += 1
                tokens += result["usage"]["completion_tokens"]
        stats = {
            "count": len(jobs),
            "valid": valid,
            "prior": prior,
            "seconds": elapsed,
            "tokens": tokens,
            "seconds_per_new_valid": elapsed / max(1, valid - prior),
            "qa": "unreviewed",
        }
        save(out / "summary.json", stats)
        print(stats)
        run.check_returncode()
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
