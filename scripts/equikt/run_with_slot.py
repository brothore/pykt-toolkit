"""Wait cleanly for GPU slot budget (respecting external running tasks) then execute train.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def active_gpu_pids() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        return len([ln.strip() for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def free_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 20000


def main() -> None:
    max_procs = int(os.environ.get("EQUIKT_MAX_GPU_PROCS", "2"))
    min_free_mib = int(os.environ.get("EQUIKT_MIN_FREE_VRAM_MIB", "7000"))
    cmd = sys.argv[1:]
    if not cmd:
        raise SystemExit("Usage: run_with_slot.py <cmd...>")

    while True:
        n_act = active_gpu_pids()
        free_mib = free_vram_mib()
        if n_act < max_procs and free_mib >= min_free_mib:
            break
        print(f"[slot-wait] active_gpu_procs={n_act}/{max_procs}, free_vram={free_mib}MiB; waiting 10s...", flush=True)
        time.sleep(10)

    env = os.environ.copy()
    env["CUDA_LAUNCH_BLOCKING"] = "0"
    env["PYTHONPATH"] = "/root/pykt-toolkit"
    t0 = time.time()
    print(f"[slot-run] starting at {time.strftime('%F %T')}: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd="/root/pykt-toolkit", env=env)
    dt = time.time() - t0
    print(f"[slot-done] rc={rc} elapsed={dt:.1f}s", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
