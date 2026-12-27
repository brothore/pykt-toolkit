"""Isolated mini-banks for a pipeline test. They cannot pass full dataset hash checks."""

import json
import sys
from pathlib import Path

import torch

from audit_pilot import audit
from encode import encode
from explain import language, sample, save
from model import Opera, Questions


def check(root, trial):
    audit(root, trial)
    if not json.loads((trial / "audit.json").read_text())["passes_structure"]:
        raise ValueError("pilot below threshold")
    verify_sample(root, trial)


def verify_sample(root, trial):
    jobs = sample(root / "items", 100)
    for grade in ["3", "45", "7"]:
        folder = trial / "mini" / grade
        (folder / "explanations").mkdir(parents=True, exist_ok=True)
        items = []
        for d, q in jobs:
            src = d / (str(q["id"]) + ".json")
            if d.parent.name != grade or not src.exists():
                continue
            q = dict(q, id=len(items))
            items.append(q)
            (folder / "explanations" / f"{q['id']}.json").write_bytes(src.read_bytes())
        if not items:
            raise ValueError("empty sample")
        save(folder / "items.json", items)
        save(folder / "map.json", {q["qid"]: q["id"] for q in items})
        lang = language(root / "items" / grade)
        out = folder / "vectors"
        encode(
            folder,
            root / "models" / ("bge-large-" + lang + "-v1.5"),
            out,
            "full",
            "exploratory-unreviewed",
        )
        for name in ["dkt", "dkvmn", "sakt", "akt", "simplekt"]:
            table = Questions(folder, out, "full", 64)
            model = Opera(table, name).eval()
            q = torch.arange(12).reshape(2, 6) % len(items)
            r = q % 2
            logits = model(q, r)
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, r[:, 1:].float()
            ).backward()
            if not table.semantic.weight.grad.norm() > 0:
                raise RuntimeError("no gradient")
            print(grade, name, "gradient OK", flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
