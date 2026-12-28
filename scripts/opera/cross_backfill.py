"""Use the released AKT lane for later independent arms, yield before the primary reaches them."""

import time, os, sys, subprocess
from pathlib import Path
from cross_stage import D, arms, I, DATA, digest, read


def allowed():
    base = Path("/sys/fs/cgroup/memory")
    metrics = dict(x.split() for x in (base / "memory.stat").read_text().splitlines())
    head = int((base / "memory.limit_in_bytes").read_text()) - int(
        (base / "memory.usage_in_bytes").read_text()
    )
    clean = (
        int(metrics["total_inactive_file"])
        - int(metrics["total_dirty"])
        - int(metrics["total_writeback"])
    )
    free = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        )
    )
    print("headroom", head, head + clean // 2, free)
    return head + clean // 2 > 8 * 1024**3 and free > 9000


def run():
    root = D / "dkvmn"
    assert (D / "akt/perm/validation_window/all_results.json").exists()
    for p, h in read(D / "ready.json").items():
        assert digest(Path(p)) == h
    start = time.monotonic()
    tags = list(arms)
    for k in ["guide-all", "plain-all", "guide-stem"]:
        d = root / k
        guard = root / tags[tags.index(k) - 1]
        if d.exists() or guard.exists() or not allowed():
            break
        cmd = [
            sys.executable,
            "-u",
            "train.py",
            DATA,
            I,
            d,
            "--device",
            "cuda",
            "--model",
            "dkvmn",
            "--mode",
            read(arms[k] / "manifest.json")["mode"],
            "--semantic",
            arms[k],
        ]
        if (root / tags[tags.index(k) - 2]).exists():
            break
        print("begin", time.time(), cmd)
        with subprocess.Popen(cmd) as child:
            print(os.getpid(), child.pid)
            while child.poll() is None:
                if guard.exists() or time.monotonic() - start > 850:
                    print("yield at epoch", time.time())
                    child.terminate()
                    child.wait()
                    return
                time.sleep(2)
            print("end", time.time(), child.returncode)
            if child.returncode != 0:
                return
        # The primary performs the independent validation window audit later.


if __name__ == "__main__":
    run()
