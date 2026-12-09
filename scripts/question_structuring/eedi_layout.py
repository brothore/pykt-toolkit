"""Fast OpenCV layout, banner, calculator-icon, and A/B/C/D circle detector for NIPS34 (Eedi) slides."""

from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Both Eedi color themes in BGR order (for fast cv2.inRange)
PALETTE_BGR = [
    ("cyan_t1", (225, 197, 120)),
    ("sky_t2", (251, 211, 137)),
    ("periwinkle_t1", (224, 157, 147)),
    ("orange_t2", (113, 181, 250)),
    ("green_t1", (135, 222, 152)),
    ("pink_t1", (169, 142, 227)),
    ("pink_t2", (211, 183, 252)),
    ("lavender_t2", (249, 164, 170)),
]

# Reference A/B/C/D circle positions on 0.jpg (640x480) for letter template extraction
_REF_QID0_BOXES = {
    "A": (70, 308, 48, 48),
    "B": (219, 309, 47, 47),
    "C": (368, 308, 48, 48),
    "D": (517, 309, 47, 47),
}


def extract_letter_signature(patch_bgr: np.ndarray) -> np.ndarray:
    """Compute normalized central luminance/color deviation pattern (28x28) of the letter inside a circle."""
    p = cv2.resize(patch_bgr, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.ogrid[:48, :48]
    r2 = (xx - 23.5) ** 2 + (yy - 23.5) ** 2
    ring = p[(r2 >= 14**2) & (r2 <= 20**2)]
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(p - bg, axis=2)
    center = dist[10:38, 10:38]
    std = float(center.std())
    if std < 1e-5:
        return np.zeros((28, 28), dtype=np.float32)
    return (center - float(center.mean())) / std


def build_letter_templates(raw_img_dir: str | Path) -> Dict[str, np.ndarray]:
    img0 = cv2.imread(str(Path(raw_img_dir) / "0.jpg"))
    if img0 is None:
        raise FileNotFoundError(f"Could not read reference slide 0.jpg in {raw_img_dir}")
    return {
        ch: extract_letter_signature(img0[y : y + h, x : x + w])
        for ch, (x, y, w, h) in _REF_QID0_BOXES.items()
    }


def detect_banners(img_bgr: np.ndarray) -> Tuple[int, int]:
    """Detect exact y_content_top (below top gray header) and y_content_bottom (above yellow footer)."""
    H, W, _ = img_bgr.shape
    # Top banner: look in top 15% of rows where row median is gray (<240)
    top_limit = int(H * 0.16)
    row_med = np.median(img_bgr[:top_limit], axis=1)  # (top_limit, 3)
    # White canvas has median ~255 across BGR
    gray_rows = np.where(row_med.mean(axis=1) < 242)[0]
    if len(gray_rows) > 0:
        y_top = int(gray_rows.max()) + 2
    else:
        y_top = int(H * 0.105)
    y_top = min(max(y_top, int(H * 0.08)), int(H * 0.15))

    # Bottom yellow banner: look in bottom 15% of rows where R & G are high and B is lower
    bot_start = int(H * 0.85)
    bot_med = np.median(img_bgr[bot_start:], axis=1)  # BGR
    # Yellow bar: R > 210, G > 170, B < 130
    yellow_rows = np.where((bot_med[:, 2] > 200) & (bot_med[:, 1] > 160) & (bot_med[:, 0] < 140))[0]
    if len(yellow_rows) > 0:
        y_bot = bot_start + int(yellow_rows.min()) - 1
    else:
        y_bot = int(H * 0.915)
    y_bot = max(min(y_bot, int(H * 0.94)), int(H * 0.88))
    return y_top, y_bot


def detect_calculator_icon(img_bgr: np.ndarray, y_top: int) -> Optional[str]:
    """Detect top-right calculator / no-calculator icon in the gray header banner.

    Returns 'not_allowed' (crossed-out calculator icon), 'allowed', or None (blank/corrupted header).
    """
    H, W, _ = img_bgr.shape
    roi = img_bgr[int(H * 0.008) : max(int(H * 0.092), y_top - 4), int(W * 0.935) : int(W * 0.992)]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    bright_mask = gray > (med + 30)
    white_frac = float(np.mean(bright_mask))
    if white_frac < 0.04:
        return None
    # Check diagonal slash (top-left -> bottom-right) vs clean calculator icon
    # On Eedi slides, the crossed-out icon has bright pixels running diagonally near the corners
    g_norm = cv2.resize(bright_mask.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST)
    tl_corner = int(g_norm[:8, :8].sum())
    br_corner = int(g_norm[24:, 24:].sum())
    if tl_corner >= 3 and br_corner >= 3:
        return "not_allowed"
    return "allowed"


def detect_circles_on_slide(
    img_bgr: np.ndarray,
    tmpls: Dict[str, np.ndarray],
    y_top: int,
    y_bot: int,
) -> Dict[str, Any]:
    """Detect the 4 A/B/C/D colored circles on an Eedi slide."""
    H, W, _ = img_bgr.shape
    scale = W / 640.0
    exp_d = 48.0 * scale

    roi = img_bgr[y_top:y_bot]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat_mask = ((hsv[:, :, 1] > 38) & (hsv[:, :, 2] > 110)).astype(np.uint8)

    masks: List[Tuple[str, np.ndarray]] = [("hsv_sat", sat_mask)]
    for tol in (38, 22):
        for cname, (cb, cg, cr) in PALETTE_BGR:
            lo = np.array([max(0, cb - tol), max(0, cg - tol), max(0, cr - tol)], dtype=np.uint8)
            hi = np.array([min(255, cb + tol), min(255, cg + tol), min(255, cr + tol)], dtype=np.uint8)
            masks.append((f"{cname}_{tol}", cv2.inRange(roi, lo, hi)))

    raw_cands: List[Dict[str, Any]] = []
    for mname, m in masks:
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[i]]
            # Allow slightly smaller circles in rare slides (down to 0.55 * exp_d)
            if not (0.55 * exp_d <= w <= 1.38 * exp_d and 0.55 * exp_d <= h <= 1.38 * exp_d):
                continue
            ratio = w / max(h, 1)
            fill = area / max(w * h, 1)
            if not (0.78 <= ratio <= 1.28 and 0.52 <= fill <= 0.89):
                continue
            patch = roi[y : y + h, x : x + w]
            # Check mean BGR is close to at least one Eedi palette color (L1 <= 110)
            comp_bgr = patch[lbl[y : y + h, x : x + w] == i].mean(axis=0)
            min_cdist = min(
                abs(float(comp_bgr[0]) - cb) + abs(float(comp_bgr[1]) - cg) + abs(float(comp_bgr[2]) - cr)
                for _, (cb, cg, cr) in PALETTE_BGR
            )
            if min_cdist > 115:
                continue
            sig = extract_letter_signature(patch)
            scores = {ch: float(np.mean(sig * tmpls[ch])) for ch in "ABCD"}
            best_ch = max(scores, key=scores.get)
            best_sc = scores[best_ch]
            if best_sc < 0.22:
                continue
            raw_cands.append(
                {
                    "bbox": [x, y + y_top, x + w, y + y_top + h],
                    "cx": x + w / 2.0,
                    "cy": y + y_top + h / 2.0,
                    "w": w,
                    "h": h,
                    "scores": scores,
                    "best_ch": best_ch,
                    "best_sc": best_sc,
                    "cdist": min_cdist,
                    "source": mname,
                    "mean_rgb": [round(float(comp_bgr[2]), 1), round(float(comp_bgr[1]), 1), round(float(comp_bgr[0]), 1)],
                }
            )

    # Deduplicate overlapping candidates (keep highest letter-match score)
    dedup: List[Dict[str, Any]] = []
    for c in sorted(raw_cands, key=lambda d: (-d["best_sc"], d["cdist"])):
        if all(
            abs(c["cx"] - k["cx"]) > 16 * scale or abs(c["cy"] - k["cy"]) > 16 * scale
            for k in dedup
        ):
            dedup.append(c)

    # If >4 candidates, pick best 4-subset with optimal 1-to-1 assignment to A,B,C,D
    assigned: Dict[str, Dict[str, Any]] = {}
    if len(dedup) >= 4:
        top_cands = dedup[:8]  # cap combinatorics
        best_total = -1e9
        best_assign: Optional[Dict[str, Dict[str, Any]]] = None
        for comb in itertools.combinations(range(len(top_cands)), 4):
            for perm in itertools.permutations("ABCD"):
                tot = sum(top_cands[idx]["scores"][ch] for idx, ch in zip(comb, perm))
                # Gentle bonus for color closeness to Eedi palette
                tot -= 0.0005 * sum(top_cands[idx]["cdist"] for idx in comb)
                if tot > best_total:
                    best_total = tot
                    best_assign = {ch: top_cands[idx] for idx, ch in zip(comb, perm)}
        if best_assign is not None:
            assigned = best_assign
    else:
        for c in dedup:
            ch = c["best_ch"]
            if ch not in assigned or c["best_sc"] > assigned[ch]["best_sc"]:
                assigned[ch] = c

    layout_type = "unknown"
    if len(assigned) == 4:
        ys = sorted(assigned[ch]["cy"] / H for ch in "ABCD")
        xs = sorted(assigned[ch]["cx"] / W for ch in "ABCD")
        if ys[-1] - ys[0] < 0.055:
            layout_type = "row_4"
        elif xs[-1] - xs[0] < 0.055:
            layout_type = "col_4"
        elif (ys[1] - ys[0] < 0.055) and (ys[3] - ys[2] < 0.055) and (ys[2] - ys[1] > 0.07):
            layout_type = "grid_2x2"
        else:
            layout_type = "scattered_in_diagram"

    return {
        "n_detected": len(assigned),
        "layout_type": layout_type,
        "circles": {
            ch: {
                "bbox_xyxy": assigned[ch]["bbox"],
                "cx": round(assigned[ch]["cx"], 1),
                "cy": round(assigned[ch]["cy"], 1),
                "score": round(assigned[ch]["scores"][ch], 3),
                "mean_rgb": assigned[ch]["mean_rgb"],
            }
            for ch in "ABCD"
            if ch in assigned
        },
        "n_raw_dedup": len(dedup),
    }


_WORKER_TMPLS: Optional[Dict[str, np.ndarray]] = None
_WORKER_IMG_DIR: Optional[str] = None


def _init_worker(raw_img_dir: str) -> None:
    global _WORKER_TMPLS, _WORKER_IMG_DIR
    _WORKER_IMG_DIR = raw_img_dir
    _WORKER_TMPLS = build_letter_templates(raw_img_dir)


def _analyze_one(qid: int) -> Dict[str, Any]:
    assert _WORKER_IMG_DIR is not None and _WORKER_TMPLS is not None
    p = os.path.join(_WORKER_IMG_DIR, f"{qid}.jpg")
    img = cv2.imread(p)
    H, W, _ = img.shape
    y_top, y_bot = detect_banners(img)
    calc = detect_calculator_icon(img, y_top)
    circ = detect_circles_on_slide(img, _WORKER_TMPLS, y_top, y_bot)
    return {
        "question_id": qid,
        "width": W,
        "height": H,
        "y_top": y_top,
        "y_bot": y_bot,
        "calculator_icon": calc,
        **circ,
    }


def analyze_all_slides(
    raw_img_dir: str | Path,
    qids: Optional[List[int]] = None,
    max_workers: int = 16,
) -> Dict[int, Dict[str, Any]]:
    if qids is None:
        qids = list(range(948))
    results: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(str(raw_img_dir),),
    ) as ex:
        for res in ex.map(_analyze_one, qids, chunksize=16):
            results[res["question_id"]] = res
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-img-dir",
        default="/data/raw_datasets/nips2020_eedi/extracted_task34/data/images",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    res = analyze_all_slides(args.raw_img_dir, max_workers=args.workers)
    counts: Dict[int, int] = {}
    layouts: Dict[str, int] = {}
    calcs: Dict[str, int] = {}
    not4 = []
    low_score = []
    for qid in sorted(res):
        r = res[qid]
        counts[r["n_detected"]] = counts.get(r["n_detected"], 0) + 1
        layouts[r["layout_type"]] = layouts.get(r["layout_type"], 0) + 1
        ck = str(r["calculator_icon"])
        calcs[ck] = calcs.get(ck, 0) + 1
        if r["n_detected"] != 4:
            not4.append((qid, r["width"], r["n_detected"], list(r["circles"].keys())))
        else:
            min_sc = min(c["score"] for c in r["circles"].values())
            if min_sc < 0.45:
                low_score.append((qid, round(min_sc, 3), r["layout_type"]))
    print("Detected circle counts:", counts)
    print("Layouts:", layouts)
    print("Calculator icons:", calcs)
    print(f"Not-4 ({len(not4)}):", not4[:30])
    print(f"Low min letter score <0.45 ({len(low_score)}):", low_score[:20])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in res.items()}, f, indent=2)
        print("Saved to", args.out)
