"""Print a reproducible plan. Run selected commands via the project scheduler."""

import argparse
import shlex
import sys
from pathlib import Path


def variants():
    yield "id", "concat", False
    for mode in ["text", "full"]:
        for frozen in [True, False]:
            yield mode, "concat", frozen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    for grade, raw in [("3", "3"), ("45", "5"), ("7", "7")]:
        for model in ["dkt", "dkvmn", "sakt", "akt", "simplekt"]:
            options = list(variants())
            if model == "dkt":
                options.append(("full", "add", False))
            for mode, fusion, freeze in options:
                name = f"{model}-{mode}-{fusion}-freeze{int(freeze)}-f{args.fold}-s{args.seed}"
                cmd = [
                    sys.executable,
                    "train.py",
                    args.source / ("jiuzhang_grade" + raw),
                    args.root / "items" / grade,
                    args.root / "runs" / grade / name,
                    "--model",
                    model,
                    "--mode",
                    mode,
                    "--fusion",
                    fusion,
                    "--device",
                    "cuda",
                    "--fold",
                    args.fold,
                    "--seed",
                    args.seed,
                ]
                if freeze:
                    cmd += ["--freeze"]
                if mode != "id":
                    directory = "text" if mode == "text" else "data/pro_emb/qid_final"
                    cmd += ["--semantic", args.root / directory / grade]
                print(shlex.join(list(map(str, cmd))))
