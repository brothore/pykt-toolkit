import re

"""Private ledger and backup including the raw paid data. No credentials."""

import csv
import hashlib
import sys
import time
import zipfile
from decimal import Decimal
from pathlib import Path

from flash_trial import read, write

F = Path("/data/opera-review/full3")
d = F / "flash"


def capture():
    ids = set()
    cost = Decimal("0")
    n = 0
    with (d / "ledger.tmp").open("w") as out:
        ledger = csv.writer(out)
        ledger.writerow(
            [
                "index",
                "attempt",
                "start",
                "end",
                "http",
                "id",
                "USD",
                "valid",
                "error",
                "input",
                "output",
                "response_sha256",
            ]
        )
        for r in (d / "bank/attempts").glob("*/*/result.json"):
            p = r.parent
            x = read(r)
            u = x.get("usage", {})
            http = read(p / "http.json")
            if "id" in x:
                if x["id"] in ids:
                    raise ValueError("duplicate response")
                ids.add(x["id"])
                cost += Decimal(x["cost"])
            n += 1
            ledger.writerow(
                [
                    p.parent.name,
                    p.name,
                    read(p / "start.json")["time"],
                    http["end"],
                    http["status"],
                    x.get("id"),
                    x.get("cost"),
                    x["valid"],
                    x.get("error"),
                    u.get("prompt_tokens"),
                    u.get("completion_tokens"),
                    hashlib.sha256((p / "response.bin").read_bytes()).hexdigest(),
                ]
            )
    (d / "ledger.tmp").replace(d / "ledger.csv")
    write(
        d / "settlement.json",
        dict(
            time=time.time(),
            attempts=n,
            charged_usd=str(cost),
            paid_responses=len(ids),
            finished=(d / "finished.json").exists(),
        ),
    )
    if (d / "finished.json").exists():
        assert n == read(d / "finished.json")["attempts"]
        from full3_flash import snapshot, KEY

        if KEY.exists():
            baseline = Decimal(str(read(F / "start-key.json")["usage"]))
            checks = []
            for delay in [0, 40, 65]:
                time.sleep(delay)
                try:
                    delta = Decimal(str(snapshot()["usage"])) - baseline
                    checks.append(
                        dict(
                            time=time.time(),
                            delta=str(delta),
                            difference=str(delta - cost),
                        )
                    )
                    if abs(delta - cost) < Decimal("0.00001"):
                        break
                except Exception as exc:
                    checks.append(dict(time=time.time(), error=type(exc).__name__))
            write(d / "final-billing.json", dict(ledger=str(cost), checks=checks))
            KEY.unlink(missing_ok=True)


def archive(name):
    folders = [F / "source", F / name]
    if name == "flash":
        used = set(read(d / "plan.json")["reused"])
        folders.extend(
            F.parent / "or1/runs/primas" / m["alias"]
            for m in read(d / "plan.json")["index"]
            if m["index"] in used
        )
    if name == "runs":
        folders.extend(
            [
                F / "flash/vectors",
                F / "qwen/vectors",
                F / "qwen/validated",
                F / "flash/validated",
            ]
        )
    tmp = F / (name + ".tmp.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        sums = []
        for folder in folders:
            for p in folder.rglob("*"):
                if (
                    p.is_file()
                    and not p.is_symlink()
                    and not p.name.endswith((".tmp", ".env"))
                ):
                    key = str(p.relative_to(F.parent))
                    b = p.read_bytes()
                    if re.search(rb"sk-or-v1-[a-zA-Z0-9_-]{16,}", b):
                        raise ValueError("credential guard")
                    z.writestr(key, b)
                    sums.append(hashlib.sha256(b).hexdigest() + "  " + key + "\n")
        z.writestr("SHA256SUMS", "".join(sums))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(F / (name + ".zip"))


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "flash":
        capture()
    archive(name)
