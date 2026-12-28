"""Contextual raw option encoding with Qwen3-Embedding. No answer roles or student inputs."""

import time
from pathlib import Path
import numpy as np
from full3_stage import R, read, write
from prepare import digest
from option_vectors import FILE

D = R / "semantic_q"
I = R / "v4/items/3"
V = R / "embed1/vectors/plain-all"
W = R / "models/Qwen3-Embedding-0.6B"


def raw_options(q):
    return [
        q["stem"] + "\n选项 " + k + ". " + v + "\n知识点 " + " ".join(q["kcs"])
        for k, v in q["options"].items()
    ]


def encode():
    import torch
    from transformers import AutoModel, AutoTokenizer

    bank = read(I / "items.json")
    mapping = read(I / "map.json")
    assert all(
        q["id"] == mapping[q["qid"]] == i
        and len(q["options"]) > 1
        and q["answer"] in q["options"]
        for i, q in enumerate(bank)
    )
    records = [
        [q["id"], list(q["options"]).index(q["answer"]), raw_options(q)] for q in bank
    ]
    lines = [s for _, _, ls in records for s in ls]
    weights = {
        p["Name"]: p["Sha256"].lower()
        for p in read(R / "embed1/files.json")["Data"]["Files"]
        if (W / p["Name"]).is_file()
    }
    assert "model.safetensors" in weights
    for p, h in weights.items():
        assert digest(W / p) == h
    tok = AutoTokenizer.from_pretrained(W, padding_side="left", local_files_only=True)
    ids = tok(lines, padding=False, truncation=False)["input_ids"]
    lengths = list(map(len, ids))
    assert max(lengths) <= 1024 and all(x[-1] == 151643 for x in ids)
    meta = dict(
        source=digest(I / "items.json"),
        mapping=digest(I / "map.json"),
        code=digest(Path(__file__)),
        weights=weights,
        count=len(lines),
        max_length=max(lengths),
    )
    if (D / "identity.json").exists():
        assert read(D / "identity.json") == meta
    else:
        write(D / "identity.json", meta)
    write(D / "records.json", records)
    print("ready", len(lines), max(lengths), time.time(), flush=True)
    model = (
        AutoModel.from_pretrained(W, dtype=torch.bfloat16, local_files_only=True)
        .eval()
        .cuda()
    )
    order = np.argsort(lengths, kind="stable")
    x = np.empty((len(lines), 1024), np.float32)
    for start in range(0, len(order), 1024):
        ix = order[start : start + 1024]
        p = D / "parts" / f"{start}.npy"
        if not p.exists():
            for j in range(0, len(ix), 32):
                idx = ix[j : j + 32]
                batch = tok.pad(
                    {"input_ids": [ids[i] for i in idx]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    h = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
                    x[idx] = torch.nn.functional.normalize(h, dim=1).cpu().numpy()
            np.save(D / "partial.npy", x[ix])
            (D / "partial.npy").replace(p)
        x[ix] = np.load(p)
        print(
            start, len(ix), torch.cuda.max_memory_allocated(), time.time(), flush=True
        )
    assert np.allclose(np.linalg.norm(x, axis=1), 1, rtol=1e-5)
    np.save(D / "components.npy", x)
    write(
        D / "components.json",
        dict(
            sha256=digest(D / "components.npy"),
            records=digest(D / "records.json"),
            truncated=0,
        ),
    )


if __name__ == "__main__":
    encode()
