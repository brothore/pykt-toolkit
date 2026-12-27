"""Verify recovered pilot records in an isolated directory; no training export."""

import json
import shutil
import sys
from pathlib import Path

from explain import sample, save, validate
from pilot_encode import verify_sample
from prepare import digest


def assemble(root, trial, retry, dest):
    meta = json.loads((retry / "summary.json").read_text())
    if meta["audit_hash"] != digest(trial / "audit.json"):
        raise ValueError("mismatched audit")
    hashes = json.loads((trial / "output_hashes.json").read_text())
    audit = json.loads((trial / "audit.json").read_text())
    flagged = {f"{g}/{i}" for g, i, _ in audit["flagged"]}
    flagged.update(f"{g}/{i}" for g, i in meta["long_solutions"])
    records = {}
    for folder, q in sample(root / "items", 100):
        grade = folder.parent.name
        name = f"{q['id']}.json"
        key = f"{grade}/{q['id']}"
        replace = key in flagged or key not in hashes
        src = retry / "retry" / grade / name if replace else folder / name
        if not replace and hashes[key] != digest(src):
            raise ValueError("changed output")
        entry = json.loads(src.read_text())
        if replace and entry["status"] != "validated":
            records[key] = {"source": "excluded", "reason": entry["status"]}
            continue
        validate(q, entry["output"])
        records[key] = {
            "source": "retry" if replace else "pilot",
            "sha256": digest(src),
        }
        dest_dir = dest / "items" / grade / "explanations"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest_dir / name)
    for g in ["3", "45", "7"]:
        for name in ["items.json", "language.json", "map.json"]:
            src = root / "items" / g / name
            if src.exists():
                shutil.copyfile(src, dest / "items" / g / name)
    shutil.copyfile(root / "items/pilot_ids.json", dest / "items/pilot_ids.json")
    counts = {
        k: sum(x["source"] == k for x in records.values())
        for k in ["pilot", "retry", "excluded"]
    }
    save(
        dest / "lineage.json",
        {"counts": counts, "items": records, "quality_approved": False},
    )
    print(counts, flush=True)


if __name__ == "__main__":
    root, trial, retry, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=False)
    assemble(root, trial, retry, dest)
    (dest / "models").symlink_to(
        (root / "models").resolve(strict=True), target_is_directory=True
    )
    verify_sample(dest, dest)
