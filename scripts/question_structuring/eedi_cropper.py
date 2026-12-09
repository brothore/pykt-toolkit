"""Layout-aware, stem-text-guided figure & option-image cropper for NIPS34 (Eedi) slides.

Uses:
  - Exact A/B/C/D circle positions & banner edges from eedi_layout.py
  - RapidOCR DBNet text boxes matched against verbatim question stem text
    (distinguishing stem text from in-diagram labels like axes, angles, coordinates, Pattern N, Line N)
  - Dedicated templates for all 26 visually-verified option-image questions
  - Embedded-circle preservation for all 8 in-diagram circle questions
  - Optional audited manual bbox overrides JSON for rare multi-region edge cases
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# Visually verified taxonomy across all 948 NIPS34 slides:
# 1. Embedded A/B/C/D circles inside the stem diagram (circles MUST stay in cropped figure)
EMBEDDED_CIRCLE_QIDS: Set[int] = {52, 86, 154, 307, 414, 459, 688, 873}

# 2. Visual-option slides (26 total): maps qid -> (template_kind, list_of_image_option_keys, has_stem_figure)
VISUAL_OPTION_SPECS: Dict[int, Tuple[str, List[str], bool]] = {
    # 4 option images, NO stem figure (10)
    4: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    85: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    323: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    492: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    520: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    674: ("row_4_below", ["A", "B", "C", "D"], False),
    700: ("row_4_above", ["A", "B", "C", "D"], False),
    706: ("row_4_below", ["A", "B", "C", "D"], False),
    814: ("grid_2x2_right", ["A", "B", "C", "D"], False),
    907: ("row_4_above", ["A", "B", "C", "D"], False),
    # 3 option images (A, B, C) + text D, NO stem figure (6)
    215: ("grid_2x2_right", ["A", "B", "C"], False),
    277: ("grid_2x2_below", ["A", "B", "C"], False),
    514: ("row_4_above", ["A", "B", "C"], False),
    704: ("grid_2x2_below", ["A", "B", "C"], False),
    820: ("row_4_above", ["A", "B", "C"], False),
    869: ("grid_2x2_right", ["A", "B", "C"], False),
    # BOTH stem figure AND 4 option images (10)
    78: ("geoboard_2x2", ["A", "B", "C", "D"], True),
    144: ("col_4_right", ["A", "B", "C", "D"], True),
    227: ("row_4_above_with_top_stem", ["A", "B", "C", "D"], True),
    508: ("row_4_above_with_top_stem", ["A", "B", "C", "D"], True),
    651: ("col_4_right", ["A", "B", "C", "D"], True),
    690: ("row_4_above_with_top_stem", ["A", "B", "C", "D"], True),
    721: ("geoboard_2x2", ["A", "B", "C", "D"], True),
    731: ("row_4_above_with_top_stem", ["A", "B", "C", "D"], True),
    817: ("col_4_right", ["A", "B", "C", "D"], True),
    895: ("col_4_right", ["A", "B", "C", "D"], True),
}

_DIAGRAM_LABEL_RE = re.compile(
    r"^(?:pattern\s*\d+|line\s*\d+|area\s*=.*|side\s*lengths?|not\s*to\s*scale|\[not\s*to\s*scale\]|multiples\s*of.*|prime\s*factors.*|diagram\s*not\s*to\s*scale)$",
    re.I,
)


def _norm_alnum(s: str) -> str:
    s = s.lower()
    s = s.replace("−", "-").replace("–", "-").replace("×", "x").replace("÷", "/")
    return re.sub(r"[^a-z0-9]", "", s)


def _fg_mask(img_bgr: np.ndarray, gray_thresh: int = 240, sat_thresh: int = 20) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return ((gray < gray_thresh) | (hsv[:, :, 1] > sat_thresh)).astype(np.uint8)


def _tight_bbox(
    mask: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad: int, W: int, H: int
) -> Optional[List[int]]:
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    sub = mask[y1:y2, x1:x2]
    ys, xs = np.where(sub > 0)
    if len(ys) == 0:
        return None
    bx1 = max(0, x1 + int(xs.min()) - pad)
    by1 = max(0, y1 + int(ys.min()) - pad)
    bx2 = min(W, x1 + int(xs.max()) + 1 + pad)
    by2 = min(H, y1 + int(ys.max()) + 1 + pad)
    return [bx1, by1, bx2, by2]


def _drop_tiny_speckles(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(mask)
    if n_cc <= 1:
        return mask
    keep = st_cc[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[lbl_cc].astype(np.uint8)


def _classify_stem_text_boxes(
    ocr_boxes: List[Dict[str, Any]],
    stem_text: str,
    canvas_xyxy: Tuple[int, int, int, int],
    img_bgr: np.ndarray,
    circles: Dict[str, Any],
    scale: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split RapidOCR boxes inside canvas_xyxy into (stem_text_boxes, diagram_label_boxes)."""
    cx1, cy1, cx2, cy2 = canvas_xyxy
    stem_norm = _norm_alnum(stem_text)
    stem_words = [w for w in re.findall(r"[a-z]{3,}", stem_text.lower())]

    stem_boxes: List[Dict[str, Any]] = []
    diag_boxes: List[Dict[str, Any]] = []

    for b in ocr_boxes:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (cx1 <= mx <= cx2 and cy1 <= my <= cy2):
            continue
        raw_t = b["text"].strip()
        txt_norm = _norm_alnum(raw_t)
        if not txt_norm or txt_norm in ("eedi", "ieedi", "eedi2018"):
            continue
        # Never classify single-character labels (e.g. 'A', 'B', 'p', 'x') as standalone stem text
        if len(txt_norm) <= 1:
            diag_boxes.append(b)
            continue
        # Explicitly protect known diagram caption labels (Pattern N, Line N, Area = ..., etc.)
        if _DIAGRAM_LABEL_RE.match(raw_t.replace(" ", "")) or _DIAGRAM_LABEL_RE.match(raw_t):
            diag_boxes.append(b)
            continue
        # Ignore boxes right on top of A/B/C/D circles
        on_circle = False
        for c in circles.values():
            ox1, oy1, ox2, oy2 = c["bbox_xyxy"]
            if ox1 - 4 <= mx <= ox2 + 4 and oy1 - 4 <= my <= oy2 + 4:
                on_circle = True
                break
        if on_circle:
            continue

        # Check whether box sits on colored/shaded background (likely inside a diagram!)
        patch = img_bgr[max(0, y1) : min(img_bgr.shape[0], y2), max(0, x1) : min(img_bgr.shape[1], x2)]
        bg_colored = False
        if patch.size > 0:
            hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            if float(np.mean(hsv_p[:, :, 1] > 35)) > 0.28:
                bg_colored = True

        # Check text match against stem_text
        is_stem = False
        if not bg_colored:
            if len(txt_norm) >= 4 and txt_norm in stem_norm:
                is_stem = True
            elif len(txt_norm) >= 5:
                hits = sum(1 for w in stem_words if w in txt_norm)
                if hits >= 2 or (
                    hits >= 1
                    and len(txt_norm) <= 18
                    and any(len(w) >= 4 and w in txt_norm for w in stem_words)
                ):
                    is_stem = True
                else:
                    grams = [txt_norm[i : i + 4] for i in range(len(txt_norm) - 3)]
                    if grams and sum(1 for g in grams if g in stem_norm) / len(grams) >= 0.55:
                        is_stem = True
            elif (
                txt_norm
                in ("who", "is", "are", "the", "an", "to", "of", "in", "on", "or", "not", "by", "this", "that")
                and txt_norm in stem_norm
            ):
                is_stem = True

        if is_stem:
            stem_boxes.append(b)
        else:
            diag_boxes.append(b)

    # Second pass: attach very short stem fragments (e.g. "p?", "x = 5.", "8r=", "2w+r=")
    # flush with confirmed stem_boxes (excluding diagram labels & single-letter diagram labels)
    if stem_boxes:
        s_x1 = min(b["bbox_xyxy"][0] for b in stem_boxes)
        s_y1 = min(b["bbox_xyxy"][1] for b in stem_boxes)
        s_x2 = max(b["bbox_xyxy"][2] for b in stem_boxes)
        s_y2 = max(b["bbox_xyxy"][3] for b in stem_boxes)
        remaining_diag = []
        for b in diag_boxes:
            raw_t = b["text"].strip()
            if _DIAGRAM_LABEL_RE.match(raw_t.replace(" ", "")) or _DIAGRAM_LABEL_RE.match(raw_t):
                remaining_diag.append(b)
                continue
            x1, y1, x2, y2 = b["bbox_xyxy"]
            tn = _norm_alnum(raw_t)
            h_overlap = (x2 >= s_x1 - 12 * scale) and (x1 <= s_x2 + 12 * scale)
            v_near = (y1 <= s_y2 + 34 * scale) and (y2 >= s_y1 - 22 * scale)
            in_stem = bool(tn) and (tn in stem_norm)
            inside_strict = (
                x1 >= s_x1 - 4 * scale
                and x2 <= s_x2 + 4 * scale
                and y1 >= s_y1 - 4 * scale
                and y2 <= s_y2 + 4 * scale
            )
            if (inside_strict and in_stem and len(tn) >= 2) or (h_overlap and v_near and len(tn) >= 2 and in_stem):
                patch = img_bgr[max(0, y1) : min(img_bgr.shape[0], y2), max(0, x1) : min(img_bgr.shape[1], x2)]
                hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV) if patch.size > 0 else None
                if hsv_p is None or float(np.mean(hsv_p[:, :, 1] > 35)) <= 0.25:
                    stem_boxes.append(b)
                    continue
            remaining_diag.append(b)
        diag_boxes = remaining_diag

    return stem_boxes, diag_boxes


def _find_best_horizontal_gap(mask: np.ndarray, y_lo: int, y_hi: int, x_lo: int, x_hi: int) -> int:
    """Find the midpoint of the widest near-empty horizontal band in [y_lo, y_hi]."""
    y_lo, y_hi = max(0, y_lo), min(mask.shape[0], y_hi)
    if y_hi <= y_lo + 4:
        return (y_lo + y_hi) // 2
    row_sums = mask[y_lo:y_hi, x_lo:x_hi].sum(axis=1)
    min_sum = int(row_sums.min())
    thresh = max(2, min_sum + 2)
    best_len, best_mid = 0, (y_lo + y_hi) // 2
    cur_start = None
    for i, val in enumerate(row_sums):
        if val <= thresh:
            if cur_start is None:
                cur_start = i
        else:
            if cur_start is not None:
                length = i - cur_start
                if length > best_len:
                    best_len, best_mid = length, y_lo + (cur_start + i) // 2
                cur_start = None
    if cur_start is not None:
        length = len(row_sums) - cur_start
        if length > best_len:
            best_len, best_mid = length, y_lo + (cur_start + len(row_sums)) // 2
    return best_mid


def _crop_visual_option_slide(
    qid: int,
    img_bgr: np.ndarray,
    lay: Dict[str, Any],
    ocr_boxes: List[Dict[str, Any]],
    stem_text: str,
) -> Dict[str, Any]:
    """Crop option images (and stem figure if present) for the 26 visual-option slides."""
    H, W, _ = img_bgr.shape
    scale = W / 640.0
    y_top = lay["y_top"] + max(2, int(3 * scale))
    y_bot = lay["y_bot"] - max(3, int(5 * scale))
    circles = lay["circles"]
    fg = _fg_mask(img_bgr, gray_thresh=240, sat_thresh=20)
    fg[:y_top, :] = 0
    fg[y_bot:, :] = 0

    fg_no_circ = fg.copy()
    for c in circles.values():
        x1, y1, x2, y2 = c["bbox_xyxy"]
        p = int(3 * scale)
        fg_no_circ[max(0, y1 - p) : min(H, y2 + p), max(0, x1 - p) : min(W, x2 + p)] = 0

    for b in ocr_boxes:
        if "scale" in b["text"].lower() or "measurement" in b["text"].lower():
            x1, y1, x2, y2 = b["bbox_xyxy"]
            fg_no_circ[max(0, y1 - 3) : min(H, y2 + 3), max(0, x1 - 3) : min(W, x2 + 3)] = 0

    kind, opt_keys, has_stem_fig = VISUAL_OPTION_SPECS[qid]
    opt_bboxes: Dict[str, List[int]] = {}
    stem_bbox: Optional[List[int]] = None
    pad = max(3, int(5 * scale))

    top_stem_boxes, _ = _classify_stem_text_boxes(
        ocr_boxes, stem_text, (0, y_top, W, int(H * 0.45)), img_bgr, circles, scale
    )
    stem_text_y2 = max((b["bbox_xyxy"][3] for b in top_stem_boxes), default=y_top + int(30 * scale))

    if kind == "row_4_above":
        cxs = {k: circles[k]["cx"] for k in "ABCD"}
        ordered = sorted("ABCD", key=lambda k: cxs[k])
        cy_min = min(circles[k]["bbox_xyxy"][1] for k in "ABCD")
        y_lo = stem_text_y2 + int(6 * scale)
        y_hi = cy_min - int(6 * scale)
        # Find exact vertical whitespace valley between adjacent options instead of raw circle midpoints!
        col_sums = fg_no_circ[y_lo:y_hi, :].sum(axis=0)
        splits = [4]
        for idx in range(3):
            x_a = int(cxs[ordered[idx]])
            x_b = int(cxs[ordered[idx + 1]])
            search_l = x_a + int(0.25 * (x_b - x_a))
            search_r = x_b - int(0.25 * (x_b - x_a))
            if search_r > search_l:
                sub_s = col_sums[search_l:search_r]
                zero_xs = np.where(sub_s <= int(sub_s.min()) + 1)[0]
                splits.append(search_l + int(np.median(zero_xs)))
            else:
                splits.append((x_a + x_b) // 2)
        splits.append(W - 4)
        for idx, k in enumerate(ordered):
            if k not in opt_keys:
                continue
            xl, xr = splits[idx], splits[idx + 1]
            # Use pad=3 (clamped to cell boundary so neighboring options never overlap!)
            bb = _tight_bbox(fg_no_circ, xl, y_lo, xr, y_hi, 3, W, H)
            if bb:
                bb[0] = max(bb[0], xl)
                bb[2] = min(bb[2], xr)
                opt_bboxes[k] = bb

    elif kind == "row_4_above_with_top_stem":
        cxs = {k: circles[k]["cx"] for k in "ABCD"}
        ordered = sorted("ABCD", key=lambda k: cxs[k])
        cy_min = min(circles[k]["bbox_xyxy"][1] for k in "ABCD")
        search_lo = max(y_top + int(55 * scale), stem_text_y2 - int(10 * scale))
        search_hi = cy_min - int(45 * scale)
        y_split = _find_best_horizontal_gap(fg_no_circ, search_lo, search_hi, 0, W)

        stem_x2 = max((b["bbox_xyxy"][2] for b in top_stem_boxes), default=int(W * 0.6))
        stem_bbox = _tight_bbox(fg_no_circ, stem_x2 + int(6 * scale), y_top + 2, W - 4, y_split, pad, W, H)

        for idx, k in enumerate(ordered):
            xl = 4 if idx == 0 else int((cxs[ordered[idx - 1]] + cxs[k]) / 2)
            xr = W - 4 if idx == 3 else int((cxs[k] + cxs[ordered[idx + 1]]) / 2)
            bb = _tight_bbox(fg_no_circ, xl, y_split, xr, cy_min - int(4 * scale), 3, W, H)
            if bb:
                opt_bboxes[k] = bb

    elif kind == "row_4_below":
        cxs = {k: circles[k]["cx"] for k in "ABCD"}
        ordered = sorted("ABCD", key=lambda k: cxs[k])
        cy_max = max(circles[k]["bbox_xyxy"][3] for k in "ABCD")
        for idx, k in enumerate(ordered):
            xl = 4 if idx == 0 else int((cxs[ordered[idx - 1]] + cxs[k]) / 2)
            xr = W - 4 if idx == 3 else int((cxs[k] + cxs[ordered[idx + 1]]) / 2)
            bb = _tight_bbox(fg_no_circ, xl, cy_max + int(4 * scale), xr, y_bot - 4, pad, W, H)
            if bb:
                opt_bboxes[k] = bb

    elif kind == "grid_2x2_right":
        x_mid = int(
            (min(circles["A"]["cx"], circles["C"]["cx"]) + max(circles["B"]["cx"], circles["D"]["cx"])) / 2
        )
        y_lo_top = stem_text_y2 + int(4 * scale)
        right_circ_x1 = min(circles["B"]["bbox_xyxy"][0], circles["D"]["bbox_xyxy"][0])
        # Compute independent horizontal whitespace split for left column (A/C) and right column (B/D)!
        cy_top = max(circles["A"]["cy"], circles["B"]["cy"])
        cy_bot = min(circles["C"]["cy"], circles["D"]["cy"])
        y_gap_lo = int(cy_top + 0.15 * (cy_bot - cy_top))
        y_gap_hi = int(cy_bot - 0.10 * (cy_bot - cy_top))
        left_x1 = max(circles["A"]["bbox_xyxy"][2], circles["C"]["bbox_xyxy"][2]) + 4
        right_x1 = max(circles["B"]["bbox_xyxy"][2], circles["D"]["bbox_xyxy"][2]) + 4
        y_mid_left = _find_best_horizontal_gap(fg_no_circ, y_gap_lo, y_gap_hi, left_x1, right_circ_x1 - 4)
        y_mid_right = _find_best_horizontal_gap(fg_no_circ, y_gap_lo, y_gap_hi, right_x1, W - 4)

        for k in opt_keys:
            cx1_c, cy1_c, cx2_c, cy2_c = circles[k]["bbox_xyxy"]
            is_left = circles[k]["cx"] < x_mid
            is_top = circles[k]["cy"] < (cy_top + cy_bot) / 2
            y_split = y_mid_left if is_left else y_mid_right
            xl = cx2_c + int(4 * scale)
            xr = (right_circ_x1 - int(6 * scale)) if is_left else (W - 4)
            yl = y_lo_top if is_top else y_split
            yh = y_split if is_top else (y_bot - int(6 * scale))
            bb = _tight_bbox(fg_no_circ, xl, yl, xr, yh, 4, W, H)
            if bb:
                bb[1] = max(bb[1], yl)
                bb[3] = min(bb[3], yh)
                opt_bboxes[k] = bb

    elif kind == "grid_2x2_below":
        x_mid = int((circles["A"]["cx"] + circles["B"]["cx"]) / 2)
        y_top_row_bot = min(circles["C"]["bbox_xyxy"][1], circles["D"]["bbox_xyxy"][1]) - int(4 * scale)
        for k in opt_keys:
            is_left = circles[k]["cx"] < x_mid
            is_top = circles[k]["cy"] < y_top_row_bot
            xl = 6 if is_left else x_mid + 2
            xr = x_mid - 2 if is_left else W - 6
            yl = circles[k]["bbox_xyxy"][3] + int(3 * scale)
            yh = y_top_row_bot if is_top else (y_bot - 4)
            bb = _tight_bbox(fg_no_circ, xl, yl, xr, yh, pad, W, H)
            if bb:
                opt_bboxes[k] = bb

    elif kind == "col_4_right":
        circ_x1 = min(circles[k]["bbox_xyxy"][0] for k in "ABCD")
        circ_x2 = max(circles[k]["bbox_xyxy"][2] for k in "ABCD")
        stem_bbox = _tight_bbox(fg_no_circ, 4, y_top + 2, circ_x1 - int(6 * scale), y_bot - 4, pad, W, H)

        ordered = sorted("ABCD", key=lambda k: circles[k]["cy"])
        cys = {k: circles[k]["cy"] for k in "ABCD"}
        for idx, k in enumerate(ordered):
            yl = y_top + 2 if idx == 0 else int((cys[ordered[idx - 1]] + cys[k]) / 2)
            yh = y_bot - 2 if idx == 3 else int((cys[k] + cys[ordered[idx + 1]]) / 2)
            bb = _tight_bbox(fg_no_circ, circ_x2 + int(4 * scale), yl, W - 4, yh, 4, W, H)
            if bb:
                opt_bboxes[k] = bb

    elif kind == "geoboard_2x2":
        # Slides 78, 721: 5 square Geo-boards (1 top-center stem, 4 options right of circles A/B/C/D)
        # Use exact geometric regions relative to the 4 circles!
        work = fg_no_circ.copy()
        for b in top_stem_boxes:
            bx1, by1, bx2, by2 = b["bbox_xyxy"]
            work[max(0, by1 - 5) : min(H, by2 + 5), max(0, bx1 - 5) : min(W, bx2 + 5)] = 0
        # On 78 & 721: A/B are on left, C/D are on right; stem board sits cleanly between left-boards and C!
        # Find exact x bounds using circle positions:
        left_x = max(circles["A"]["bbox_xyxy"][2], circles["B"]["bbox_xyxy"][2]) + 4
        c_x1 = min(circles["C"]["bbox_xyxy"][0], circles["D"]["bbox_xyxy"][0]) - 4
        right_x = max(circles["C"]["bbox_xyxy"][2], circles["D"]["bbox_xyxy"][2]) + 4
        y_mid_ab = int((circles["A"]["cy"] + circles["B"]["cy"]) / 2)
        y_mid_cd = int((circles["C"]["cy"] + circles["D"]["cy"]) / 2)
        # Find gap between A's board and stem board in x (between left_x + 60 and c_x1 - 20)
        col_s = work[stem_text_y2 + 6 : y_mid_ab, :].sum(axis=0)
        # Stem board sits in [x_stem_l, c_x1] at top (y in [stem_text_y2+4, y_mid_ab - 20])
        # A's board sits strictly right of A's circle; stem board sits ABOVE A's board's top OR to its right!
        # Use tight connected-component detection on thin outer gray box (morph close with 3x3 only!)
        k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k3)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(closed)
        boards = []
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if 70 * scale <= w <= 170 * scale and 70 * scale <= h <= 170 * scale:
                bb = _tight_bbox(work, x, y, x + w, y + h, 3, W, H)
                if bb:
                    boards.append(bb)
        if len(boards) >= 5:
            # Topmost board (minimum y1) is stem board; remaining 4 assigned to closest circle A/B/C/D
            boards_sorted = sorted(boards, key=lambda b: b[1])
            stem_bbox = boards_sorted[0]
            rem = list(boards_sorted[1:])
            for k in opt_keys:
                cx, cy = circles[k]["cx"], circles[k]["cy"]
                best_b = min(rem, key=lambda b: abs((b[1] + b[3]) / 2 - cy) + abs(b[0] - cx) * 0.8)
                opt_bboxes[k] = best_b
                rem.remove(best_b)

    return {
        "stem_bbox": stem_bbox if has_stem_fig else None,
        "option_bboxes": opt_bboxes,
        "includes_option_markers": False,
        "method": f"visual_option:{kind}",
    }


def compute_slide_crops(
    qid: int,
    img_bgr: np.ndarray,
    lay: Dict[str, Any],
    ocr_boxes: List[Dict[str, Any]],
    stem_text: str,
    has_figure: bool,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute stem_bbox and/or option_bboxes for any NIPS34 slide."""
    if overrides and str(qid) in overrides:
        ov = overrides[str(qid)]
        return {
            "stem_bbox": ov.get("stem_bbox"),
            "option_bboxes": ov.get("option_bboxes", {}),
            "stem_mask_rects": ov.get("stem_mask_rects", []),
            "includes_option_markers": ov.get("includes_option_markers", qid in EMBEDDED_CIRCLE_QIDS),
            "method": "manual_override",
        }

    if qid in VISUAL_OPTION_SPECS:
        return _crop_visual_option_slide(qid, img_bgr, lay, ocr_boxes, stem_text)

    if not has_figure:
        return {
            "stem_bbox": None,
            "option_bboxes": {},
            "includes_option_markers": False,
            "method": "text_only",
        }

    H, W, _ = img_bgr.shape
    scale = W / 640.0
    y_top = lay["y_top"] + max(2, int(3 * scale))
    y_bot = lay["y_bot"] - max(3, int(5 * scale))
    circles = lay["circles"]
    lt = lay["layout_type"]
    embedded = qid in EMBEDDED_CIRCLE_QIDS
    pad = max(4, int(6 * scale))

    fg_full = _fg_mask(img_bgr, gray_thresh=240, sat_thresh=20)
    fg_full[:y_top, :] = 0
    fg_full[y_bot:, :] = 0

    # Step 1: Determine candidate stem+figure canvas (excluding non-embedded option region)
    left_vertical_ext = False
    if embedded:
        canvas = (0, y_top, W, y_bot)
    elif lt == "row_4":
        min_cy1 = min(c["bbox_xyxy"][1] for c in circles.values())
        min_cx1 = min(c["bbox_xyxy"][0] for c in circles.values())
        # Check for a CONTINUOUS tall vertical graphic (thermometer / elevator) crossing y=min_cy1
        # strictly to the left of circle A (so option A's text below circles NEVER false-triggers!)
        left_lim = max(0, min_cx1 - int(12 * scale))
        if left_lim > int(50 * scale):
            band = fg_full[max(y_top, min_cy1 - int(25 * scale)) : min(y_bot, min_cy1 + int(25 * scale)), :left_lim]
            # Require ink present on BOTH sides AND crossing the exact row min_cy1!
            cross_row = fg_full[max(0, min_cy1 - 3) : min(H, min_cy1 + 4), :left_lim]
            if int(cross_row.sum()) > int(10 * scale) and int(fg_full[min_cy1:y_bot, :left_lim].sum()) > int(100 * scale * scale):
                # Verify it is vertically connected across min_cy1
                n_v, lbl_v, st_v, _ = cv2.connectedComponentsWithStats(fg_full[:, :left_lim])
                for vi in range(1, n_v):
                    vx, vy, vw, vh, va = [int(z) for z in st_v[vi]]
                    if vy < min_cy1 - int(20 * scale) and (vy + vh) > min_cy1 + int(20 * scale) and vh > int(120 * scale):
                        left_vertical_ext = True
                        break
        canvas = (0, y_top, W, max(y_top + 10, min_cy1 - int(6 * scale)))
    elif lt == "col_4":
        mean_cx = float(np.mean([c["cx"] for c in circles.values()]))
        if mean_cx > W * 0.40:
            min_cx1 = min(c["bbox_xyxy"][0] for c in circles.values())
            canvas = (0, y_top, max(10, min_cx1 - int(6 * scale)), y_bot)
        else:
            # Circles on left; options text to the right of circles — figure is right of option text!
            max_cx2 = max(c["bbox_xyxy"][2] for c in circles.values())
            canvas = (min(W - 10, max_cx2 + int(6 * scale)), y_top, W, y_bot)
    elif lt == "grid_2x2":
        min_cy1 = min(c["bbox_xyxy"][1] for c in circles.values())
        min_cx1 = min(c["bbox_xyxy"][0] for c in circles.values())
        max_cx2 = max(c["bbox_xyxy"][2] for c in circles.values())
        # If all 4 circles are on the left half (e.g. Q316, Q647), diagram sits on right full height!
        if max_cx2 < W * 0.52 and int(fg_full[min_cy1:y_bot, max_cx2 + int(30 * scale) :].sum()) > int(120 * scale * scale):
            canvas = (max_cx2 + int(24 * scale), y_top, W, y_bot)
        elif min_cy1 > H * 0.42:
            canvas = (0, y_top, W, min_cy1 - int(6 * scale))
        elif min_cx1 > W * 0.35:
            canvas = (0, y_top, min_cx1 - int(6 * scale), y_bot)
        else:
            canvas = (0, y_top, W, y_bot)
    else:
        canvas = (0, y_top, W, y_bot)

    cx1, cy1, cx2, cy2 = canvas
    fg = fg_full.copy()
    fg[:cy1, :] = 0
    fg[cy2:, :] = 0
    fg[:, :cx1] = 0
    fg[:, cx2:] = 0

    if not embedded:
        for c in circles.values():
            x1, y1, x2, y2 = c["bbox_xyxy"]
            fg[max(0, y1 - 4) : min(H, y2 + 4), max(0, x1 - 4) : min(W, x2 + 4)] = 0

    # If left_vertical_ext (thermometer / elevator on row_4), directly crop the left vertical graphic full height!
    if left_vertical_ext:
        min_cx1 = min(c["bbox_xyxy"][0] for c in circles.values())
        # Also exclude any text strictly to the right of the vertical column
        strip = _drop_tiny_speckles(fg_full[:, : max(10, min_cx1 - int(10 * scale))], min_area=4)
        # Note: thermometer tick labels (-10..10 and +9) can sit right next to thermometer up to circle_A_x1 - 10,
        # or slightly past it above min_cy1! Include horizontal band up to stem text left edge!
        all_sb, _ = _classify_stem_text_boxes(ocr_boxes, stem_text, (0, y_top, W, y_bot), img_bgr, circles, scale)
        right_lim = min((b["bbox_xyxy"][0] - int(6 * scale) for b in all_sb), default=min_cx1 - int(10 * scale))
        # Mask out option circles & option text below min_cy1
        ext_fg = fg_full.copy()
        min_cy1 = min(c["bbox_xyxy"][1] for c in circles.values())
        ext_fg[min_cy1 - 4 :, max(10, min_cx1 - int(10 * scale)) :] = 0
        ext_fg[:, right_lim:] = 0
        ext_fg = _drop_tiny_speckles(ext_fg, min_area=4)
        bb = _tight_bbox(ext_fg, 0, y_top, right_lim, y_bot, pad, W, H)
        if bb:
            return {
                "stem_bbox": bb,
                "option_bboxes": {},
                "includes_option_markers": False,
                "method": "left_vertical_ext",
            }

    # Step 2: Classify RapidOCR boxes across full content area
    all_stem_boxes, all_diag_boxes = _classify_stem_text_boxes(
        ocr_boxes, stem_text, (0, y_top, W, y_bot), img_bgr, circles, scale
    )
    stem_boxes_overlap = [
        b
        for b in all_stem_boxes
        if b["bbox_xyxy"][2] >= cx1 - int(6 * scale)
        and b["bbox_xyxy"][0] <= cx2 + int(6 * scale)
        and b["bbox_xyxy"][3] >= cy1 - int(4 * scale)
        and b["bbox_xyxy"][1] <= cy2 + int(4 * scale)
    ]
    stem_boxes = [
        b
        for b in all_stem_boxes
        if cx1 <= (b["bbox_xyxy"][0] + b["bbox_xyxy"][2]) / 2 <= cx2
        and cy1 <= (b["bbox_xyxy"][1] + b["bbox_xyxy"][3]) / 2 <= cy2
    ]
    diag_boxes = [
        b
        for b in all_diag_boxes
        if cx1 <= (b["bbox_xyxy"][0] + b["bbox_xyxy"][2]) / 2 <= cx2
        and cy1 <= (b["bbox_xyxy"][1] + b["bbox_xyxy"][3]) / 2 <= cy2
    ]

    # On col_4 with circles on right, mask top-right stem boxes generously so 'W'/'D'/'T' never bleed into left grids!
    if lt == "col_4" and not embedded and float(np.mean([c["cx"] for c in circles.values()])) > W * 0.40:
        right_stem = [b for b in all_stem_boxes if b["bbox_xyxy"][0] > W * 0.38]
        if right_stem:
            rs_x1 = min(b["bbox_xyxy"][0] for b in right_stem)
            rs_y1 = max(y_top, min(b["bbox_xyxy"][1] for b in right_stem) - int(6 * scale))
            rs_y2 = min(y_bot, max(b["bbox_xyxy"][3] for b in right_stem) + int(6 * scale))
            fg[rs_y1:rs_y2, max(0, rs_x1 - int(8 * scale)) :] = 0

    # Step 3: Build graphic-seed mask with generous stem-box padding so ascenders/descenders never leak!
    seed = fg.copy()
    stem_pad = max(6, int(8 * scale))
    for b in stem_boxes_overlap:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        seed[max(0, y1 - stem_pad) : min(H, y2 + stem_pad), max(0, x1 - stem_pad) : min(W, x2 + stem_pad)] = 0
    for b in diag_boxes:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        p = int(2 * scale)
        seed[max(0, y1 - p) : min(H, y2 + p), max(0, x1 - p) : min(W, x2 + p)] = 0

    # Detect missed FULL-WIDTH top stem line immediately above stem_boxes (e.g. Q108/Q810 where bold+underline "not" broke OCR)
    if stem_boxes:
        sy1_init = min(b["bbox_xyxy"][1] for b in stem_boxes)
        sx1_init = min(b["bbox_xyxy"][0] for b in stem_boxes)
        sx2_init = max(b["bbox_xyxy"][2] for b in stem_boxes)
        if (sx2_init - sx1_init) > 0.38 * W and int(16 * scale) <= (sy1_init - y_top) <= int(48 * scale):
            above_patch = img_bgr[y_top : sy1_init - 2, cx1:cx2]
            above_seed = seed[y_top : sy1_init - 2, cx1:cx2]
            ys_ab, xs_ab = np.where(above_seed > 0)
            if len(ys_ab) > 40:
                ab_h = int(ys_ab.max() - ys_ab.min() + 1)
                ab_w = int(xs_ab.max() - xs_ab.min() + 1)
                hsv_ab = cv2.cvtColor(above_patch, cv2.COLOR_BGR2HSV)
                colored_px = int(np.sum((hsv_ab[:, :, 1] > 40) & (above_seed > 0)))
                # Require wide (>45% of slide width), thin (<=26px), purely black text band!
                if colored_px < 15 and ab_h <= int(26 * scale) and ab_w >= int(0.45 * W):
                    stem_boxes = list(stem_boxes) + [
                        {"bbox_xyxy": [cx1, y_top, cx2, sy1_init - 1], "text": "<missed_top_line>"}
                    ]
                    stem_boxes_overlap = list(stem_boxes_overlap) + [
                        {"bbox_xyxy": [cx1, y_top, cx2, sy1_init - 1], "text": "<missed_top_line>"}
                    ]
                    seed[y_top : sy1_init + 2, cx1:cx2] = 0

    # Step 4: Clean geometric half-plane partition separating stem_boxes from graphic seed!
    if stem_boxes:
        sx1 = min(b["bbox_xyxy"][0] for b in stem_boxes)
        sy1 = min(b["bbox_xyxy"][1] for b in stem_boxes)
        sx2 = max(b["bbox_xyxy"][2] for b in stem_boxes)
        sy2 = max(b["bbox_xyxy"][3] for b in stem_boxes)

        ink_below = int(seed[min(cy2, sy2 + int(4 * scale)) : cy2, cx1:cx2].sum())
        ink_above = int(seed[cy1 : max(cy1, sy1 - int(4 * scale)), cx1:cx2].sum())
        ink_right = int(seed[cy1:cy2, min(cx2, sx2 + int(4 * scale)) : cx2].sum())
        ink_left = int(seed[cy1:cy2, cx1 : max(cx1, sx1 - int(4 * scale))].sum())

        best_dir, best_ink = max(
            [("below", ink_below), ("above", ink_above), ("right", ink_right), ("left", ink_left)],
            key=lambda t: t[1],
        )
        total_seed = int(seed.sum()) + 1

        if best_ink / total_seed >= 0.65 and best_ink >= int(40 * scale * scale):
            if best_dir == "below":
                rx1, ry1, rx2, ry2 = cx1, sy2 + int(3 * scale), cx2, cy2
            elif best_dir == "above":
                rx1, ry1, rx2, ry2 = cx1, cy1, cx2, sy1 - int(3 * scale)
            elif best_dir == "right":
                rx1, ry1, rx2, ry2 = sx2 + int(3 * scale), cy1, cx2, cy2
            else:
                rx1, ry1, rx2, ry2 = cx1, cy1, sx1 - int(3 * scale), cy2

            half_fg = fg.copy()
            for b in stem_boxes_overlap:
                x1, y1, x2, y2 = b["bbox_xyxy"]
                half_fg[max(0, y1 - stem_pad) : min(H, y2 + stem_pad), max(0, x1 - stem_pad) : min(W, x2 + stem_pad)] = 0

            # Allow connected graphic components anchored inside the half-plane to keep parts that slightly
            # poke past rx1/ry1 (e.g. Q36 triangle corner, Q874 red star) WITHOUT pulling in stem_boxes!
            sub_clean = _drop_tiny_speckles(half_fg[ry1:ry2, rx1:rx2], min_area=3)
            half_fg[ry1:ry2, rx1:rx2] = sub_clean
            bb = _tight_bbox(half_fg, rx1, ry1, rx2, ry2, pad, W, H)
            if bb:
                return {
                    "stem_bbox": bb,
                    "option_bboxes": {},
                    "includes_option_markers": embedded,
                    "method": f"halfplane_{best_dir}",
                }

    # Step 5: Fallback — erase confirmed stem_boxes cleanly (plus tiny speckles), keep all remaining figure ink!
    fig_mask = fg.copy()
    for b in stem_boxes_overlap:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        fig_mask[max(0, y1 - stem_pad) : min(H, y2 + stem_pad), max(0, x1 - stem_pad) : min(W, x2 + stem_pad)] = 0
    fig_mask = _drop_tiny_speckles(fig_mask, min_area=4)
    bb = _tight_bbox(fig_mask, cx1, cy1, cx2, cy2, pad, W, H)
    return {
        "stem_bbox": bb,
        "option_bboxes": {},
        "includes_option_markers": embedded,
        "method": "fallback_mask_stem",
    }
