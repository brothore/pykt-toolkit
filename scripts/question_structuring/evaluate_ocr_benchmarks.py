"""Compare local OCR/VLM benchmark outputs side-by-side against audited NIPS34 ground truth
and visualize MinerU 2.5 layout bounding boxes vs our Eedi CV/DBNet crops.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

CACHE_DIR = Path("/data/structured_datasets/nips_task34/cache")
RAW_IMG_DIR = Path("/data/raw_datasets/nips2020_eedi/extracted_task34/data/images")
GT_PATH = Path("/data/structured_datasets/nips_task34/questions.json")

PILOT_QIDS = [0, 1, 2, 4, 10, 138, 240, 459]


def render_mineru_layout_sheet(mineru_data: Dict[str, Any], out_path: Path) -> None:
    cols, rows = 4, 2
    tw, th = 420, 315
    canvas = np.full((rows * th, cols * tw, 3), 240, dtype=np.uint8)
    color_map = {
        "text": (0, 180, 0),
        "title": (0, 140, 255),
        "equation": (200, 0, 200),
        "image": (220, 60, 0),
        "table": (0, 180, 180),
        "header": (130, 130, 130),
        "footer": (130, 130, 130),
    }
    for idx, qid in enumerate(PILOT_QIDS):
        im = cv2.imread(str(RAW_IMG_DIR / f"{qid}.jpg"))
        H, W, _ = im.shape
        item = mineru_data["items"].get(str(qid), {})
        for blk in item.get("blocks", []):
            bb = blk.get("bbox")
            btype = str(blk.get("type", "unknown"))
            if bb and len(bb) == 4:
                # MinerU2.5 bboxes are normalized [0..1] (or [0..1000] in raw tags)
                vals = [float(v) for v in bb]
                if max(vals) <= 1.05:
                    x1, y1, x2, y2 = int(vals[0] * W), int(vals[1] * H), int(vals[2] * W), int(vals[3] * H)
                else:
                    x1, y1, x2, y2 = int(vals[0] * W / 1000), int(vals[1] * H / 1000), int(vals[2] * W / 1000), int(vals[3] * H / 1000)
                col = color_map.get(btype, (0, 0, 220))
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                cv2.putText(im, btype[:8], (x1 + 2, max(14, y1 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (195, 22), (20, 20, 20), -1)
        cv2.putText(
            im,
            f"Q{qid} MinerU2.5 ({item.get('n_blocks', 0)} blks)",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 255),
            1,
        )
        r, c = divmod(idx, cols)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = im
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> None:
    gt = json.load(open(GT_PATH, encoding="utf-8"))
    for name in ["bench_mineru25.json", "bench_qwen3vl2b.json", "bench_paddleocr_vl.json", "bench_pix2text_mfr.json"]:
        p = CACHE_DIR / name
        if not p.exists():
            continue
        data = json.load(open(p, encoding="utf-8"))
        print(f"\n==================== {data['engine']} ({data['repo']}, device={data['device']}) ====================")
        times = [v["elapsed_s"] for v in data["items"].values()]
        print(f"Load: {data['load_seconds']}s | Mean per slide: {sum(times)/max(len(times),1):.2f}s")
        for qid in PILOT_QIDS:
            rec = data["items"].get(str(qid))
            if not rec:
                continue
            g = gt[str(qid)]
            print(f"\n--- Q{qid} ({rec['elapsed_s']}s) ---")
            print(f"  GT stem : {g['stem']['text_latex']!r}")
            print(f"  GT opts : { {k: v['text_latex'] or '[IMG]' for k, v in g['options'].items()} }")
            if data["engine"] == "mineru25":
                for blk in rec["blocks"]:
                    btype = str(blk.get("type") or "")
                    print(f"  MinerU [{btype:10s}] bbox={blk.get('bbox')} | {blk.get('content')!r}")
            elif data["engine"] == "qwen3vl2b":
                print(f"  Qwen3VL : {rec.get('parsed_json') or rec.get('raw_output')}")
            elif data["engine"] == "paddleocr_vl":
                print(f"  PaddleVL: {rec.get('raw_output')!r}")
            elif data["engine"] == "pix2text_mfr":
                print(f"  P2T-MFR : {rec.get('predictions')}")
        if data["engine"] == "mineru25":
            out_img = CACHE_DIR / "mineru25_layout_pilot8.jpg"
            render_mineru_layout_sheet(data, out_img)
            print(f"\nSaved MinerU 2.5 layout overlay sheet to {out_img}")


if __name__ == "__main__":
    main()
