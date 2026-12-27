"""After the ledger reconciles, schedule only unseen IDs from the original request manifest."""

import csv
from decimal import Decimal
import full3_flash as flash

prepare = flash.prepare


def remaining():
    jobs = prepare()
    folder = flash.F / "flash"
    with (folder / "recovery2/ledger.csv").open() as f:
        rows = list(csv.DictReader(f))
    seen = {int(r["index"]) for r in rows}
    assert len(rows) == 9200 and len({r["id"] for r in rows}) == len(rows)
    assert sum(Decimal(r["USD"]) for r in rows) == Decimal("0.828466376")
    done = {int(p.stem) for p in (flash.B / "explanations").glob("*.json")}
    if not {int(r["index"]) for r in rows if r["valid"] == "True"} <= done:
        raise RuntimeError("lost prior success")
    pending = [j for j in jobs if j[0]["id"] not in seen]
    assert len(pending) == 181
    print(
        "Prior paid IDs excluded:",
        len(seen),
        "remaining cohort:",
        len(pending),
        flush=True,
    )
    return pending


if __name__ == "__main__":
    flash.prepare = remaining
    flash.main()
