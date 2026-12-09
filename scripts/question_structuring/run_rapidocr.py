"""Parallel CPU RapidOCR runner for NIPS34 (Eedi) slides.

Produces per-image DBNet text polygon boxes + recognized text + confidence scores.
Explicitly runs CPU-only (CUDA_VISIBLE_DEVICES='') with 1 thread per ONNXRuntime worker
so host GPU training jobs are never disturbed.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_ENGINE = None
_IMG_DIR = None


def _init_ocr_worker(img_dir: str) -> None:
    global _ENGINE, _IMG_DIR
    _IMG_DIR = img_dir
    from rapidocr_onnxruntime import RapidOCR

    _ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)


def _run_one(qid: int) -> Dict[str, Any]:
    assert _ENGINE is not None and _IMG_DIR is not None
    p = os.path.join(_IMG_DIR, f"{qid}.jpg")
    t0 = time.perf_counter()
    res, _ = _ENGINE(p)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    boxes: List[Dict[str, Any]] = []
    if res:
        for poly, txt, score in res:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            boxes.append(
                {
                    "bbox_xyxy": [
                        int(round(min(xs))),
                        int(round(min(ys))),
                        int(round(max(xs))),
                        int(round(max(ys))),
                    ],
                    "text": str(txt),
                    "score": round(float(score), 4),
                }
            )
    return {
        "question_id": qid,
        "elapsed_ms": dt_ms,
        "boxes": boxes,
    }


def run_all(
    raw_img_dir: str | Path,
    out_path: str | Path,
    qids: Optional[List[int]] = None,
    max_workers: int = 16,
) -> Dict[str, Any]:
    if qids is None:
        qids = list(range(948))
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_ocr_worker,
        initargs=(str(raw_img_dir),),
    ) as ex:
        for rec in ex.map(_run_one, qids, chunksize=8):
            results[str(rec["question_id"])] = rec
    wall_s = round(time.perf_counter() - t0, 2)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".json.tmp")
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_images": len(results),
                "wall_seconds": wall_s,
                "workers": max_workers,
                "items": results,
            },
            f,
            ensure_ascii=False,
        )
    os.replace(tmp_p, out_p)
    return {"n_images": len(results), "wall_seconds": wall_s, "out_path": str(out_p)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-img-dir",
        default="/data/raw_datasets/nips2020_eedi/extracted_task34/data/images",
    )
    parser.add_argument(
        "--out",
        default="/data/structured_datasets/nips_task34/cache/rapidocr_raw.json",
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    summary = run_all(args.raw_img_dir, args.out, max_workers=args.workers)
    print(json.dumps(summary, indent=2))
