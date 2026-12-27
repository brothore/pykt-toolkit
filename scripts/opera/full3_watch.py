"""Observe this finite batch locally and notify the originating session once per event."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/data/opera-review/full3")
WATCH = ROOT / "watch"
CLI = "/root/.local/bin/codex"


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    tmp.replace(p)


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=45)


def notify(events):
    msg = (
        "OPERA 本地监控自动唤醒（用户已要求跟进）。"
        + "，".join(events)
        + "。请先读 /root/pykt-toolkit/AGENTS.md，核查 /data/opera-review/full3、tsp 队列、GPU 和账单。按本轮累计7元API及18 GPU小时上限主动处理故障，保留所有中间结果和原始响应，不重复付费；完成后核验开发验证对比与归档，向用户报告。监控程序会继续检查未结束任务，无须重复创建。"
    )
    r = run(CLI, "queue", "--thread", sys.argv[1], "--message", msg, "--resume")
    save(
        WATCH / f"notify-{time.time_ns()}.json",
        dict(
            events=events,
            code=r.returncode,
            stdout=r.stdout[:500],
            stderr=r.stderr[:500],
        ),
    )
    return r.returncode == 0


def tick(state):
    jobs = {}
    for key in ("cpu", "gpu"):
        for line in (ROOT / (key + "_jobs.tsv")).read_text().splitlines():
            name, j = line.split()
            if int(j) in (239, 240):
                continue
            jobs[j] = name
    now = time.time()
    listing = run("tsp", "-l")
    listing.check_returncode()
    fields = {
        v[0]: v
        for line in listing.stdout.splitlines()
        if (v := line.split()) and v[0] in jobs
    }
    status = {}
    alerts = {}
    active = False
    for j, name in jobs.items():
        row = fields.get(j, [j, "missing"])
        phase = row[1]
        if phase == "finished":
            phase += "-" + row[3]
        status[name] = phase
        if phase in ("running", "queued"):
            active = True
            if phase == "running":
                p = {
                    "qwen": "qwen/run.log",
                    "flash-resume": "flash/progress.json",
                    "qwen-stage": "qwen-stage/status.json",
                    "flash-stage": "flash-stage/status.json",
                }.get(name)
                if (
                    p
                    and (ROOT / p).exists()
                    and now - (ROOT / p).stat().st_mtime > 1200
                ):
                    alerts[j + "stall"] = name + " 已20分钟无更新"
        elif phase != "finished-0":
            alerts[j + phase] = name + " 任务 " + j + " 状态 " + phase
        elif name in ("flash-ledger2", "qwen", "flash-stage", "qwen-stage", "bundle"):
            alerts[j + "done"] = name + " 已完成"
    if (ROOT / "flash/progress.json").exists():
        meta = load(ROOT / "flash/progress.json")
        if (
            meta.get("paused")
            and now - meta.get("utc", now) > 450
            and not (ROOT / "flash/finished.json").exists()
        ):
            alerts["pause" + str(meta.get("attempts"))] = (
                "Flash 已暂停，请检查扣费和续跑"
            )
        if (
            float(meta.get("reserved_and_settled_usd", 0)) > 0.87
            and not (ROOT / "flash/finished.json").exists()
        ):
            alerts["budget"] = "Flash 接近 0.90 美元安全上限"
    if not active and "missing" not in status.values():
        alerts["terminal"] = "队列结束，请检查是否全部成功"
    fresh = {k: v for k, v in alerts.items() if k not in state["sent"]}
    if fresh and now - state.get("last", 0) > 120 and notify(list(fresh.values())):
        state["sent"].extend(fresh)
        state["last"] = now
    state.update(time=now, status=status, pid=os.getpid())
    save(WATCH / "state.json", state)
    return "terminal" in state["sent"]


if __name__ == "__main__":
    WATCH.mkdir(exist_ok=True)
    mutex = (WATCH / "lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = load(WATCH / "state.json") or dict(sent=[])
    for _ in range(1440):
        try:
            if tick(state):
                break
        except Exception as e:
            print(time.time(), type(e).__name__, str(e)[:100], flush=True)
        time.sleep(60)
