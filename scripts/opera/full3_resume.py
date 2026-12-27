"""Recover bounded transport failures only after the key and response ledger agree."""

import time, sys, subprocess, shutil
from decimal import Decimal
from full3_flash import B, F, read, write, snapshot
from full3_archive import capture


def main():
    for n in range(5):
        folder = F / "flash" / ("restart-" + str(time.time_ns()))
        folder.mkdir()
        proc = subprocess.run([sys.executable, "-u", "full3_flash.py"])
        if proc.returncode == 0:
            return
        holds = [
            p
            for p in (B / "attempts").glob("*/*/hold.json")
            if not (p.parent / "result.json").exists()
        ]
        if not holds or len(holds) > 12:
            raise RuntimeError("manual inspection required")
        for p in holds:
            if (
                read(p)["error"]
                not in ("SSLError", "ConnectionError", "ConnectTimeout", "ReadTimeout")
                or (p.parent / "response.bin").exists()
            ):
                raise RuntimeError("unsettled reply")
        capture()
        for name in ["progress.json", "ledger.csv", "settlement.json"]:
            shutil.copy2(F / "flash" / name, folder / name)
        billed = Decimal(read(folder / "settlement.json")["charged_usd"])
        time.sleep(150)
        for delay in (0, 35):
            time.sleep(delay)
            if (
                Decimal(str(snapshot()["usage"]))
                - Decimal(str(read(F / "start-key.json")["usage"]))
                != billed
            ):
                raise RuntimeError("billing mismatch, no retry")
        for p in holds:
            d = p.parent
            write(
                d / "reconciliation.json",
                dict(time=time.time(), delta=str(billed), charged=False),
            )
            d.rename(folder / (d.parent.name + "-" + d.name + "-unbilled"))
    raise RuntimeError("transport retry limit")


if __name__ == "__main__":
    main()
