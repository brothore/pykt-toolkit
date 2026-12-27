"""Offline Qwen embedding factorial experiment. Static fields only."""

import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from prepare import digest
from explain import save
from compare import compare
from full3_stage import DATA, R, call
from transformers import AutoModel, AutoTokenizer

D = R / "embed1"
ITEMS = R / "v4/items/3"
WEIGHTS = R / "models/Qwen3-Embedding-0.6B"
BASE = R / "v4/runs/text/validation_window"
INSTRUCTION = "Represent this math problem for knowledge tracing, focusing on the reasoning steps, prerequisite skills, and likely student misconceptions."


def query(q, whole, guide):
    s = q["stem"]
    if whole:
        s += (
            "\n选项 "
            + " ".join(f"{k}. {v}" for k, v in q["options"].items())
            + "\n正确答案 "
            + q["answer"]
            + "\n知识点 "
            + " ".join(q["kcs"])
        )
    return f"Instruct: {INSTRUCTION}\nQuery: {s}" if guide else s


def read(p):
    return json.loads(p.read_text())


def encode(model, tok, out, whole, guide):
    items = read(ITEMS / "items.json")
    mapping = read(ITEMS / "map.json")
    lines = [query(q, whole, guide) for q in items]
    assert len(items) == len(mapping) == 9292 and all(
        i == q["id"] == mapping[q["qid"]] and not q.get("invalid") and lines[i]
        for i, q in enumerate(items)
    )
    bge = R / "v4/text/3"
    ref = bge / "question_embeddings_overall.npy"
    assert digest(ref) == read(bge / "manifest.json")["sha256"]
    scale = float(np.linalg.norm(np.load(ref), axis=1).mean())
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        mode="full" if whole else "text",
        qa="static only, no generated explanations",
        model=WEIGHTS.name,
        map_hash=digest(ITEMS / "map.json"),
        items_hash=digest(ITEMS / "items.json"),
        code=digest(Path(__file__)),
        weights=digest(D / "files.json"),
        scale=scale,
        guide=guide,
        whole=whole,
        coverage=1.0,
        truncated=0,
    )
    if (out / "identity.json").exists():
        assert read(out / "identity.json") == meta
    else:
        save(out / "identity.json", meta)
    if (out / "manifest.json").exists():
        return
    save(out / "inputs.json", lines)
    ids = tok(lines, padding=False, truncation=False)["input_ids"]
    assert max(map(len, ids)) <= 1024 and all(x[-1] == tok.convert_tokens_to_ids("<|endoftext|>") for x in ids)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    a = np.empty((len(ids), 1024), np.float32)
    for start in range(0, len(ids), 512):
        idx = order[start : start + 512]
        p = out / f"{start}.npy"
        if not p.exists():
            for j in range(0, len(idx), 32):
                ii = idx[j : j + 32]
                batch = tok.pad(
                    {"input_ids": [ids[i] for i in ii]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    h = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
                    a[ii] = (
                        (torch.nn.functional.normalize(h, dim=1) * scale).cpu().numpy()
                    )
            np.save(out / "tmp.npy", a[idx])
            (out / "tmp.npy").replace(p)
        a[idx] = np.load(p)
        print(
            out.name,
            start,
            len(idx),
            time.time(),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    assert np.allclose(np.linalg.norm(a, axis=1), scale, rtol=1e-5)
    (out / "data").mkdir(exist_ok=True)
    save(out / "data/no_q.json", [])
    dest = out / "question_embeddings_overall.npy"
    np.save(dest, a)
    save(out / "manifest.json", dict(meta, sha256=digest(dest)))


def run(guide):
    tok = AutoTokenizer.from_pretrained(
        WEIGHTS, padding_side="left", local_files_only=True
    )
    model = (
        AutoModel.from_pretrained(WEIGHTS, dtype=torch.bfloat16, local_files_only=True)
        .eval()
        .cuda()
    )
    print(os.getpid(), torch.cuda.get_device_name(), torch.__version__, time.time())
    for whole in (False, True):
        name = ("guide" if guide else "plain") + ("-all" if whole else "-stem")
        emb = D / "vectors" / name
        encode(model, tok, emb, whole, guide)
        out = D / "runs" / name
        val = out / "validation_window"
        if not (out / "all_results.json").exists():
            call(
                "train.py",
                DATA,
                ITEMS,
                out,
                "--mode",
                "full" if whole else "text",
                "--device",
                "cuda",
                "--semantic",
                emb,
            )
        if not (val / "all_results.json").exists():
            call("windows.py", out, cpu=True)
        result = compare(BASE, val)
        save(val / "vs-bge.json", result)
        print(name, result["delta"], time.time())
        if result["passed"]:
            break


if __name__ == "__main__":
    run(bool(int(sys.argv[1])))
