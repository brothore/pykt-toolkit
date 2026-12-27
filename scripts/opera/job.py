"""Single GPU job guard. Only signal subprocesses started by this job."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def resources():
    c = Path("/sys/fs/cgroup/memory")
    stats = dict(line.split() for line in (c / "memory.stat").read_text().splitlines())
    free = int((c / "memory.limit_in_bytes").read_text()) - int(
        (c / "memory.usage_in_bytes").read_text()
    )
    cached = max(
        0, int(stats["inactive_file"]) - int(stats["dirty"]) - int(stats["writeback"])
    )
    gpu = int(
        command(
            "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
        )
    )
    return {
        "free_mib": gpu,
        "hard_free": free,
        "conservative": free + cached // 2,
        "cuda": command(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"
        ),
    }


def record(name):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(folder / (name + ".json"))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "completed.json").exists():
        sys.exit("already completed")
    args = sys.argv[3:]
    budget = int(sys.argv[2])
    start = time.monotonic()
    before = resources()
    meta = {
        "argv": args,
        "pid": os.getpid(),
        "start": time.time(),
        "initial": before,
        "timeout": budget,
        "git": command("git", "rev-parse", "HEAD"),
        "hashes": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
        "flags": {
            k: os.environ.get(k)
            for k in [
                "CUDA_LAUNCH_BLOCKING",
                "CUBLAS_WORKSPACE_CONFIG",
                "CUDA_DEVICE_SM_LIMIT",
                "CUDA_DEVICE_MEMORY_LIMIT_0",
                "TS_JOBID",
            ]
        },
    }
    child = None
    stop = []
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, lambda *_: stop.append(True))
    try:
        # Permit one explicitly identified companion for independent light workloads.
        peer = os.environ.get("OPERA_PEER_CUDA_PID")
        shared = bool(peer and peer.isdecimal() and before["cuda"] == peer)
        meta["peer_pid"] = peer
        if (
            (before["cuda"] and not shared)
            or before["free_mib"] < (11264 if shared else 17000)
            or (shared and before["conservative"] < 10 * 2**30)
            or before["conservative"] < 6 * 2**30
        ):
            raise RuntimeError("resource preflight")
        with (folder / "run.log").open("a") as log:
            child = subprocess.Popen(
                args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            meta["child"] = child.pid
            while child.poll() is None:
                state = resources()
                meta.update(latest=state, elapsed=time.monotonic() - start)
                if shared:
                    with (folder / "resources.jsonl").open("a") as stream:
                        print(
                            json.dumps(dict(state, elapsed=meta["elapsed"])),
                            file=stream,
                        )
                record("status")
                if (
                    stop
                    or meta["elapsed"] > budget
                    or state["free_mib"] < 6144
                    or state["conservative"] < 6 * 2**30
                ):
                    raise RuntimeError("resource or time limit or stop")
                time.sleep(3)
            if child.returncode:
                raise RuntimeError(f"child exit {child.returncode}")
    except BaseException as exc:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        meta.update(end=time.time(), error=str(exc))
        record("stopped" if stop else "failed")
        raise
    meta.update(end=time.time(), exit_code=0)
    record("completed")
