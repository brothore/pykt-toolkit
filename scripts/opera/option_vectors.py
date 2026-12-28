"""Recover option-level CLS vectors from audited Flash answers without regeneration."""

import hashlib, json, sys, zipfile, time
from pathlib import Path
import numpy as np
from prepare import digest
from full3_stage import F, R, read, write

D = R / "semantic_ab"
I = F / "flash/validated"
V = F / "flash/vectors"
BGE = R / "models/bge-large-zh-v1.5"
FILE = "question_embeddings_overall.npy"


def prepare():
    from encode import texts

    source = read(I / "items.json")
    mapping = read(I / "map.json")
    audit = read(I / "audit.json")
    meta = read(V / "manifest.json")
    assert (
        digest(I / "items.json") == meta["items_hash"]
        and digest(I / "map.json") == meta["map_hash"]
    )
    assert digest(V / FILE) == meta["sha256"]
    missing = read(V / "data/no_q.json")
    assert (
        missing == [i for i, q in enumerate(source) if q.get("invalid")]
        and len(missing) == 49
    )
    records = []
    with zipfile.ZipFile(F / "flash.zip") as z:
        for i, q in enumerate(source):
            assert mapping[q["qid"]] == q["id"] == i
            if i in missing:
                continue
            key = f"full3/flash/bank/explanations/{i}.json"
            b = (
                (I / "explanations" / f"{i}.json").read_bytes()
                if str(i) in audit["repairs"]
                else z.read(key)
            )
            assert hashlib.sha256(b).hexdigest() == audit["hashes"][str(i)]
            y = json.loads(b)["output"]
            lines = texts(q, y)
            assert len(lines) >= 3 and q["answer"] == y["correct_answer"]
            records.append([i, list(q["options"]).index(q["answer"]) + 1, lines])
    assert len(records) == 9243
    write(D / "records.json", records)
    write(
        D / "source.json",
        dict(
            code=digest(Path(__file__)),
            records=digest(D / "records.json"),
            audit=digest(I / "audit.json"),
            weights=digest(BGE / "pytorch_model.bin"),
            original=meta,
        ),
    )
    print("validated", len(records), sum(len(x[-1]) for x in records), time.time())


def encode():
    import torch
    from transformers import AutoTokenizer, AutoModel

    info = read(D / "source.json")
    assert (
        digest(Path(__file__)) == info["code"]
        and digest(D / "records.json") == info["records"]
    )
    assert digest(BGE / "pytorch_model.bin") == info["weights"]
    records = read(D / "records.json")
    lines = [s for i, a, ls in records for s in ls]
    tok = AutoTokenizer.from_pretrained(BGE, local_files_only=True)
    model = AutoModel.from_pretrained(BGE, local_files_only=True).eval().cuda()
    lengths = np.array(tok(lines, return_length=True, verbose=False)["length"])
    order = np.argsort(lengths, kind="stable")
    vectors = np.empty((len(lines), 1024), np.float32)
    for start in range(0, len(lines), 1024):
        ix = order[start : start + 1024]
        p = D / f"chunk-{start}.npy"
        if not p.exists():
            for j in range(0, len(ix), 32):
                idx = ix[j : j + 32]
                t = tok(
                    [lines[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    vectors[idx] = (
                        model(**t).last_hidden_state[:, 0].float().cpu().numpy()
                    )
            np.save(D / "partial.npy", vectors[ix])
            (D / "partial.npy").replace(p)
        vectors[ix] = np.load(p)
        print(
            start,
            len(ix),
            lengths[ix].max(),
            torch.cuda.max_memory_allocated(),
            time.time(),
            flush=True,
        )
    orig = np.load(V / FILE)
    avg = np.zeros_like(orig)
    offset = 0
    for i, a, ls in records:
        avg[i] = vectors[offset : offset + len(ls)].mean(0)
        offset += len(ls)
    diff = np.abs(avg - orig)
    print("error", diff.max(), diff.mean())
    np.save(D / "components.npy", vectors)
    assert (
        np.isfinite(vectors).all()
        and diff.max() < 0.001
        and (lengths > 512).sum() == info["original"]["truncated"]
    )
    write(
        D / "components.json",
        dict(
            sha256=digest(D / "components.npy"),
            max_error=float(diff.max()),
            mean_error=float(diff.mean()),
            count=len(lines),
            truncated=int((lengths > 512).sum()),
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "encode": encode}[sys.argv[1]]()
