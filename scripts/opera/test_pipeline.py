import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from encode import encode, pool
from explain import sample, save
from model import Opera, Questions
from train import check_window, sequences


def check(root):
    assert np.allclose(pool(np.arange(10).reshape(5, 2), [5]), [[4, 5]])
    jobs = sample(root / "items", 100)
    assert len(jobs) == 300
    for grade, src, lang in [("3", "3", "en"), ("45", "5", "zh"), ("7", "7", "zh")]:
        d = root / "items" / grade
        source = Path("/data/pykt_datasets/data/jiuzhang_grade" + src)
        records = {}
        for uid, t, _ in sequences(
            source, d, "test_window_sequences_quelevel.csv", 0, "test"
        ):
            records.setdefault(uid, []).extend(
                [(int(q), int(y), 0.0) for q, y, m in t.T[1:] if m]
            )
        check_window(source, d, records)
        print(grade, len(records), "aligned")
        if grade == "7":
            continue
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            items = json.loads((d / "items.json").read_text())[:4]
            items[-1]["invalid"] = True
            save(p / "items.json", items)
            save(p / "map.json", {v["qid"]: v["id"] for v in items})
            try:
                Questions(p, p / "vectors", "text", 64)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("missing file not blocked")
            encode(
                p,
                root / "models" / ("bge-large-" + lang + "-v1.5"),
                p / "vectors",
                "text",
                None,
            )
            for freeze in (False, True):
                table = Questions(p, p / "vectors", "text", 64, freeze)
                m = Opera(table)
                m(
                    torch.tensor([[0, 1, 2, 3]]), torch.tensor([[1, 0, 1, 0]])
                ).sum().backward()
                assert (table.semantic.weight.grad is None) == freeze
                assert (
                    table.proj.weight.grad.norm() > 0
                    and table.random.weight.grad[3].norm() > 0
                )
            print(lang, "gradients OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
