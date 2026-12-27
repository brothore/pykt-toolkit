"""Run after generation. One input string per component, never concatenate options."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from explain import save, validate
from prepare import digest


def texts(q, y):
    validate(q, y)
    result = [q["stem"]]
    for letter in q["options"]:
        v = y["analysis"]["option_" + letter]
        parts = [
            v["reasoning"],
            ", ".join(f"{k}={n}" for k, n in v["mastery_level"].items()),
        ]
        for e in v.get("error_analysis", {}).get("error_types", []):
            parts.extend([e["type"], e["description"], e["suggestion"]])
        result.append("\n".join(parts))
    return result


def pool(vectors, counts):
    if sum(counts) != len(vectors):
        raise ValueError("component count")
    return np.stack([arr.mean(0) for arr in np.split(vectors, np.cumsum(counts)[:-1])])


def encode(d, model_dir, out, mode, qa):
    from transformers import AutoModel, AutoTokenizer

    items = json.loads((d / "items.json").read_text())
    mapping = json.loads((d / "map.json").read_text())
    if [mapping[q["qid"]] for q in items] != list(range(len(items))):
        raise ValueError("ID order")
    if mode == "full" and not qa:
        raise ValueError("explicit QA status required")
    valid = []
    missing = []
    for i, q in enumerate(items):
        if q["id"] != i:
            raise ValueError("row mismatch")
        if q.get("invalid"):
            missing.append(i)
            continue
        lines = [q["stem"]]
        if mode == "full":
            src = d / "explanations" / f"{i}.json"
            lines = texts(q, json.loads(src.read_text())["output"])
        valid.append((i, lines))
    if not valid:
        raise ValueError("no usable items")
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
    )
    matrix = np.zeros((len(items), 1024), np.float32)
    truncated = 0
    with torch.inference_mode():
        for start in range(0, len(valid), 8):
            if start % 800 == 0:
                print("BGE", start, len(valid), "truncated", truncated, flush=True)
            batch = valid[start : start + 8]
            lines = [t for _, lst in batch for t in lst]
            truncated += sum(
                n > 512 for n in tok(lines, return_length=True, verbose=False)["length"]
            )
            inputs = tok(
                lines,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            cls = model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()
            matrix[[i for i, _ in batch]] = pool(cls, [len(lst) for _, lst in batch])
    if (
        not np.isfinite(matrix).all()
        or np.flatnonzero(~matrix.any(1)).tolist() != missing
    ):
        raise ValueError("invalid BGE vectors")
    dest = out / "question_embeddings_overall.npy"
    np.save(out / "partial.npy", matrix)
    (out / "partial.npy").replace(dest)
    save(out / "data/no_q.json", missing)
    save(
        out / "manifest.json",
        {
            "mode": mode,
            "model": model_dir.name,
            "map_hash": digest(d / "map.json"),
            "items_hash": digest(d / "items.json"),
            "sha256": digest(dest),
            "coverage": len(valid) / len(items),
            "truncated": truncated,
            "qa": qa if mode == "full" else "stem only",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["items", "model", "out"]:
        p.add_argument(a, type=Path)
    p.add_argument("--mode", choices=["text", "full"], required=True)
    p.add_argument("--qa", choices=["exploratory-unreviewed"])
    a = p.parse_args()
    encode(a.items, a.model, a.out, a.mode, a.qa)
