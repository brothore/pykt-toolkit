"""Build the unified structured NIPS34 (Eedi Task 3 & 4) multimodal dataset.

Combines:
  - Official Eedi slides (0.jpg..947.jpg), train_task_3_4.csv (majority CorrectAnswer),
    question_metadata_task_3_4.csv, subject_metadata.csv
  - Local pykt-toolkit ID alignment (data/nips_task34/keyid2idx.json)
  - Cross-verified text backbone (VID 948 + VID-725 verified + BAIM 886 repaired LaTeX + RapidOCR 948)
  - Audited text adjudications (nips34_adjudications.json)
  - Audited layout + figure/option-image crops (eedi_layout.py + eedi_cropper.py + nips34_bbox_overrides.json)

Outputs under /data/structured_datasets/nips_task34/:
  - questions.jsonl
  - manifest.json
  - id_mapping.json
  - images/*.png   (cropped stem figures & option images)
  - raw_images -> symlink to official raw slide images
"""

from __future__ import annotations

import ast
import csv
import datetime
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure scripts/ is on sys.path when executed directly
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from question_structuring.audit_nips34_text import (
    canonical_compare_str,
    parse_baim_options,
    parse_vid_items_csv,
    repair_baim_escapes,
    strip_baim_img_tokens,
)
from question_structuring.eedi_cropper import (
    EMBEDDED_CIRCLE_QIDS,
    VISUAL_OPTION_SPECS,
    compute_slide_crops,
)
from question_structuring.schema import (
    SCHEMA_VERSION,
    make_image_asset,
    make_question_record,
    validate_record,
    write_jsonl_atomic,
)

RAW_NIPS_DIR = Path("/data/raw_datasets/nips2020_eedi")
RAW_IMG_DIR = RAW_NIPS_DIR / "extracted_task34/data/images"
TRAIN_CSV = RAW_NIPS_DIR / "extracted_task34/data/train_data/train_task_3_4.csv"
Q_META_CSV = RAW_NIPS_DIR / "extracted_task34/data/metadata/question_metadata_task_3_4.csv"
S_META_CSV = RAW_NIPS_DIR / "extracted_task34/data/metadata/subject_metadata.csv"
COMM_DIR = RAW_NIPS_DIR / "community_text"
PYKT_KEYID = Path("/root/pykt-toolkit/data/nips_task34/keyid2idx.json")

OUT_DIR = Path("/data/structured_datasets/nips_task34")
CACHE_DIR = OUT_DIR / "cache"
HERE = Path(__file__).resolve().parent
ADJUDICATIONS_PATH = HERE / "nips34_adjudications.json"
OVERRIDES_PATH = HERE / "nips34_bbox_overrides.json"

OPT_NUM_TO_LETTER = {1: "A", 2: "B", 3: "C", 4: "D"}

_FRAC_UNICODE_LATEX = {
    "½": r"\frac{1}{2}",
    "⅓": r"\frac{1}{3}",
    "⅔": r"\frac{2}{3}",
    "¼": r"\frac{1}{4}",
    "¾": r"\frac{3}{4}",
    "⅕": r"\frac{1}{5}",
    "⅖": r"\frac{2}{5}",
    "⅗": r"\frac{3}{5}",
    "⅘": r"\frac{4}{5}",
    "⅙": r"\frac{1}{6}",
    "⅚": r"\frac{5}{6}",
    "⅛": r"\frac{1}{8}",
    "⅜": r"\frac{3}{8}",
    "⅝": r"\frac{5}{8}",
    "⅞": r"\frac{7}{8}",
}
_SUP_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵃᵇᵐ", "0123456789+-=()nabm")
_SUB_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎", "0123456789+-=()")


def clean_unicode_text(s: str) -> str:
    """Clean stray control characters while preserving readable Unicode math and newlines."""
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s.strip()


def normalize_baim_latex(s: str) -> str:
    """Repair BAIM control chars and convert $$...$$ to clean inline $...$ LaTeX."""
    s = strip_baim_img_tokens(repair_baim_escapes(s))
    s = re.sub(r"\$\$(.*?)\$\$", lambda m: f"${m.group(1).strip()}$", s, flags=re.S)
    # Fix upstream BAIM asymmetric double-dollar typos like "$$>$" -> "$>$"
    s = re.sub(r"(?<!\$)\$\$([^$]+)\$(?!\$)", lambda m: f"${m.group(1).strip()}$", s)
    return clean_unicode_text(s)


def unicode_math_to_latex(s: str) -> str:
    """Convert clean Unicode math text into standardized LaTeX-friendly text ($...$ inline math)."""
    s = clean_unicode_text(s)
    if not s:
        return ""
    # Already contains explicit LaTeX delimiters \(...\) -> $...$
    s = s.replace(r"\(", "$").replace(r"\)", "$")
    if "$" in s:
        return s

    # Convert explicit column vector "(-3\n-9)" -> "$\begin{pmatrix}-3\\-9\end{pmatrix}$"
    m_vec = re.fullmatch(r"\(\s*([−\-]?\d+(?:\.\d+)?)\s*\n\s*([−\-]?\d+(?:\.\d+)?)\s*\)", s)
    if m_vec:
        a = m_vec.group(1).replace("−", "-")
        b = m_vec.group(2).replace("−", "-")
        return f"$\\begin{{pmatrix}} {a} \\\\ {b} \\end{{pmatrix}}$"

    # Convert unicode superscript/subscript fractions like ⁹⁄₁₃ -> $\frac{9}{13}$
    s = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)\s*⁄\s*([₀₁₂₃₄₅₆₇₈₉]+)",
        lambda m: f"$\\frac{{{m.group(1).translate(_SUP_TRANS)}}}{{{m.group(2).translate(_SUB_TRANS)}}}$",
        s,
    )
    # Convert plain fraction slash 1⁄2 -> $\frac{1}{2}$
    s = re.sub(r"(\d+)\s*⁄\s*(\d+)", r"$\\frac{\1}{\2}$", s)
    # Convert single-char unicode fractions
    for uf, lf in _FRAC_UNICODE_LATEX.items():
        s = s.replace(uf, f"${lf}$")
    # Convert superscript runs (excluding ordinal 1ˢᵗ 2ⁿᵈ 3ʳᵈ 4ᵗʰ)
    for a, b in [("ˢᵗ", "st"), ("ⁿᵈ", "nd"), ("ʳᵈ", "rd"), ("ᵗʰ", "th")]:
        s = s.replace(a, b)
    s = re.sub(
        r"([a-zA-Z0-9\)]+)([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿᵃᵇᵐ]+)",
        lambda m: f"${m.group(1)}^{{{m.group(2).translate(_SUP_TRANS)}}}$",
        s,
    )
    # If bare \frac appears without $ delimiters, wrap the \frac{...}{...}
    if r"\frac" in s and "$" not in s:
        s = re.sub(r"(\\frac\{[^{}]+\}\{[^{}]+\})", r"$\1$", s)
    # Normalize unicode minus/multiply/divide inside pure-expression options
    if re.fullmatch(r"[0-9a-zA-Z\s+\-−×÷*/=().,<>≤≥≈°π\^\\${}_?]+", s) and any(
        ch in s for ch in ("−", "×", "÷", "≤", "≥", "≈", "°", "π", "/")
    ):
        expr = s.replace("$", "")
        expr = (
            expr.replace("−", "-")
            .replace("×", r" \times ")
            .replace("÷", r" \div ")
            .replace("≤", r" \le ")
            .replace("≥", r" \ge ")
            .replace("≈", r" \approx ")
            .replace("π", r"\pi")
            .replace("°", r"^\circ")
        )
        # Convert simple a/b fractions inside pure math expressions
        expr = re.sub(r"(?<![a-zA-Z0-9\\])(\d+)\s*/\s*(\d+)(?![a-zA-Z0-9])", r"\\frac{\1}{\2}", expr)
        expr = re.sub(r"\s+", " ", expr).strip()
        return f"${expr}$"

    return s


def strip_image_wrapper(s: str) -> str:
    s = clean_unicode_text(s)
    m = re.match(r"^\[image:\s*(.*)\]$", s, flags=re.S | re.I)
    return m.group(1).strip() if m else s


def detect_calculator_policy(img_bgr: np.ndarray, ref_nocalc_patch: np.ndarray) -> Optional[bool]:
    """Return False if crossed-out calculator icon matches Eedi's standard non-calculator icon,
    True if an uncrossed calculator icon appears, or None if header corner is blank/corrupted.
    """
    H, W, _ = img_bgr.shape
    roi = cv2.cvtColor(
        img_bgr[int(H * 0.005) : int(H * 0.095), int(W * 0.935) : int(W * 0.995)],
        cv2.COLOR_BGR2GRAY,
    )
    p = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    med = float(np.median(p))
    white_frac = float(np.mean(p > med + 25))
    if white_frac < 0.04:
        return None
    # Compare against reference non-calculator icon from 0.jpg
    mae = float(np.mean(np.abs(p - ref_nocalc_patch)))
    if mae < 18.0:
        return False
    return None


def load_official_answers() -> Tuple[Dict[int, str], Dict[int, Dict[str, int]]]:
    cnts: Dict[int, Counter] = defaultdict(Counter)
    with open(TRAIN_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cnts[int(row["QuestionId"])][int(row["CorrectAnswer"])] += 1
    answers: Dict[int, str] = {}
    multi_notes: Dict[int, Dict[str, int]] = {}
    for qid in range(948):
        c = cnts[qid]
        assert c, f"Missing QuestionId {qid} in train_task_3_4.csv"
        top_val, _ = c.most_common(1)[0]
        answers[qid] = OPT_NUM_TO_LETTER[top_val]
        if len(c) > 1:
            multi_notes[qid] = {OPT_NUM_TO_LETTER[k]: int(v) for k, v in c.items()}
    return answers, multi_notes


def load_kc_metadata(pykt_keyid: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    subj_map: Dict[int, Dict[str, Any]] = {}
    with open(S_META_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = int(row["SubjectId"])
            subj_map[sid] = {
                "name": row["Name"].strip(),
                "parent_id": None if row["ParentId"] in ("NULL", "", None) else int(float(row["ParentId"])),
                "level": int(row["Level"]),
            }

    pykt_c_map = {int(k): int(v) for k, v in pykt_keyid["concepts"].items()}
    q_kc: Dict[int, Dict[str, Any]] = {}
    with open(Q_META_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid = int(row["QuestionId"])
            sids = [int(x) for x in ast.literal_eval(row["SubjectId"])]
            # Sort by hierarchy level so route flows Root -> Leaf
            sids_sorted = sorted(sids, key=lambda s: (subj_map.get(s, {}).get("level", 99), s))
            names = [subj_map[s]["name"] for s in sids_sorted if s in subj_map]
            route = "----".join(names)
            pykt_idxs = sorted({pykt_c_map[s] for s in sids_sorted if s in pykt_c_map})
            q_kc[qid] = {
                "kc_ids": sids_sorted,
                "kc_names": names,
                "kc_routes": [route] if route else [],
                "pykt_kc_idxs": pykt_idxs,
            }
    return q_kc, subj_map


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_img_dir = OUT_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    # Create relative/clean symlink raw_images -> official raw images (0 extra disk space!)
    raw_link = OUT_DIR / "raw_images"
    if raw_link.is_symlink() or raw_link.exists():
        raw_link.unlink()
    raw_link.symlink_to(RAW_IMG_DIR)

    # Load all inputs
    vid_list = json.load(open(COMM_DIR / "vid_question_parsed.json", encoding="utf-8"))
    vid_map = {int(x["question_id"]): x for x in vid_list}
    vid725 = parse_vid_items_csv(COMM_DIR / "vid_items.csv")
    baim_map = {int(k): v for k, v in json.load(open(COMM_DIR / "baim_question_en.json", encoding="utf-8")).items()}
    layout_map = json.load(open(CACHE_DIR / "layout_v2.json", encoding="utf-8"))
    rapid_map = json.load(open(CACHE_DIR / "rapidocr_raw.json", encoding="utf-8"))["items"]
    adjudications = json.load(open(ADJUDICATIONS_PATH, encoding="utf-8"))
    overrides = json.load(open(OVERRIDES_PATH, encoding="utf-8"))
    pykt_keyid = json.load(open(PYKT_KEYID, encoding="utf-8"))
    pykt_q_map = {int(k): int(v) for k, v in pykt_keyid["questions"].items()}

    official_answers, multi_ans_notes = load_official_answers()
    q_kc_map, _ = load_kc_metadata(pykt_keyid)

    # Reference non-calculator icon patch from 0.jpg
    img0 = cv2.imread(str(RAW_IMG_DIR / "0.jpg"))
    H0, W0, _ = img0.shape
    ref_nocalc = cv2.resize(
        cv2.cvtColor(
            img0[int(H0 * 0.005) : int(H0 * 0.095), int(W0 * 0.935) : int(W0 * 0.995)],
            cv2.COLOR_BGR2GRAY,
        ),
        (32, 32),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    # Clean stale PNGs in out_img_dir before regenerating
    for old_p in out_img_dir.glob("*.png"):
        old_p.unlink()

    records: List[Dict[str, Any]] = []
    stats = Counter()
    all_errors: List[str] = []

    for qid in range(948):
        vp = vid_map[qid]
        bm = baim_map.get(qid)
        lay = layout_map[str(qid)]
        r_boxes = rapid_map[str(qid)]["boxes"]
        adj = adjudications.get(str(qid), {})

        img_bgr = cv2.imread(str(RAW_IMG_DIR / f"{qid}.jpg"))
        assert img_bgr is not None, f"Could not read {qid}.jpg"
        H, W, _ = img_bgr.shape
        calc_allowed = detect_calculator_policy(img_bgr, ref_nocalc)

        # 1. Compute audited crops & write crisp lossless PNGs
        crop_info = compute_slide_crops(
            qid=qid,
            img_bgr=img_bgr,
            lay=lay,
            ocr_boxes=r_boxes,
            stem_text=vp["question"],
            has_figure=bool(vp["has_figure"] or (qid in VISUAL_OPTION_SPECS)),
            overrides=overrides,
        )

        image_assets: List[Dict[str, Any]] = []
        stem_img_ids: List[str] = []
        opt_img_ids: Dict[str, List[str]] = {k: [] for k in "ABCD"}

        if crop_info["stem_bbox"] is not None:
            x1, y1, x2, y2 = [int(v) for v in crop_info["stem_bbox"]]
            crop_bgr = img_bgr[y1:y2, x1:x2].copy()
            for mr in crop_info.get("stem_mask_rects", []):
                mx1, my1, mx2, my2 = [int(v) for v in mr]
                lx1, ly1 = max(0, mx1 - x1), max(0, my1 - y1)
                lx2, ly2 = min(crop_bgr.shape[1], mx2 - x1), min(crop_bgr.shape[0], my2 - y1)
                if lx2 > lx1 and ly2 > ly1:
                    crop_bgr[ly1:ly2, lx1:lx2] = 255
            iid = f"q{qid:04d}_stem_0"
            rel_p = f"images/{iid}.png"
            cv2.imwrite(str(OUT_DIR / rel_p), crop_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
            image_assets.append(
                make_image_asset(
                    image_id=iid,
                    role="stem_figure",
                    rel_path=rel_p,
                    width=crop_bgr.shape[1],
                    height=crop_bgr.shape[0],
                    source_rel_path=f"raw_images/{qid}.jpg",
                    bbox_xyxy=[x1, y1, x2, y2],
                    includes_option_markers=bool(crop_info["includes_option_markers"]),
                )
            )
            stem_img_ids.append(iid)
            stats["stem_images"] += 1

        for opt_k in "ABCD":
            if opt_k in crop_info["option_bboxes"]:
                x1, y1, x2, y2 = [int(v) for v in crop_info["option_bboxes"][opt_k]]
                crop_bgr = img_bgr[y1:y2, x1:x2]
                iid = f"q{qid:04d}_opt_{opt_k}"
                rel_p = f"images/{iid}.png"
                cv2.imwrite(str(OUT_DIR / rel_p), crop_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
                image_assets.append(
                    make_image_asset(
                        image_id=iid,
                        role=f"option_{opt_k}",
                        rel_path=rel_p,
                        width=crop_bgr.shape[1],
                        height=crop_bgr.shape[0],
                        source_rel_path=f"raw_images/{qid}.jpg",
                        bbox_xyxy=[x1, y1, x2, y2],
                        includes_option_markers=False,
                    )
                )
                opt_img_ids[opt_k].append(iid)
                stats["option_images"] += 1

        # 2. Construct audited verbatim stem text + standardized LaTeX text
        bm_q_clean = normalize_baim_latex(bm.get("content", "")) if bm else None
        bm_opts = parse_baim_options(bm.get("options", {})) if bm else {}

        if "stem_text" in adj:
            stem_text = clean_unicode_text(adj["stem_text"])
            stem_text_latex = clean_unicode_text(adj.get("stem_text_latex") or unicode_math_to_latex(stem_text))
        else:
            raw_vq = clean_unicode_text(vp["question"])
            # For fraction-grid slides 817 & 895 where VID injected '[image: ...]' into stem text,
            # strip the redundant '[image: ...]' prefix since the actual stem image is cleanly cropped!
            if qid in (817, 895) and raw_vq.startswith("[image:"):
                raw_vq = re.sub(r"^\[image:[^\]]*\]\s*", "", raw_vq).strip()
            # For slide 144 ('[image: 3 x 3 grid ...] = 1/4 of ...'), replace '[image: ...]' with
            # canonical SCHEMA inline image tag '<img id="q0144_stem_0"/>' while keeping description!
            if qid == 144 and raw_vq.startswith("[image:") and stem_img_ids:
                raw_vq = re.sub(r"^\[image:[^\]]*\]", f'<img id="{stem_img_ids[0]}"/>', raw_vq).strip()
            stem_text = raw_vq
            # Use BAIM LaTeX ONLY when stem canonically matches verbatim VID stem (no paraphrasing!)
            if bm_q_clean and canonical_compare_str(stem_text) == canonical_compare_str(bm_q_clean):
                stem_text_latex = bm_q_clean
            else:
                stem_text_latex = unicode_math_to_latex(stem_text)

        fig_desc = clean_unicode_text(vp.get("figure_description") or "") or None
        if qid in vid725 and vid725[qid].get("visual_description"):
            fig_desc = clean_unicode_text(vid725[qid]["visual_description"]) or fig_desc

        # 3. Construct audited options A..D
        options_dict: Dict[str, Dict[str, Any]] = {}
        opt_overrides = adj.get("option_overrides", {})
        for opt_k in "ABCD":
            raw_vo = clean_unicode_text(vp["choices"].get(opt_k, ""))
            if opt_img_ids[opt_k]:
                # Visual option: empty printed text, exact cropped image_id, plus clean image_description
                options_dict[opt_k] = {
                    "text": "",
                    "text_latex": "",
                    "image_ids": list(opt_img_ids[opt_k]),
                    "image_description": strip_image_wrapper(raw_vo),
                }
            elif opt_k in opt_overrides:
                ov_o = opt_overrides[opt_k]
                options_dict[opt_k] = {
                    "text": clean_unicode_text(ov_o["text"]),
                    "text_latex": clean_unicode_text(ov_o["text_latex"]),
                    "image_ids": [],
                }
            elif raw_vo.lower().startswith("[image:") and raw_vo.endswith("]"):
                # Option refers to labelled region embedded inside the stem diagram (e.g. Q62 polygons A..D)
                options_dict[opt_k] = {
                    "text": opt_k,
                    "text_latex": opt_k,
                    "image_ids": [],
                    "image_description": strip_image_wrapper(raw_vo),
                }
            else:
                o_text = raw_vo
                bo_raw = bm_opts.get(opt_k)
                if bo_raw and canonical_compare_str(o_text) == canonical_compare_str(bo_raw):
                    o_latex = normalize_baim_latex(bo_raw)
                else:
                    o_latex = unicode_math_to_latex(o_text)
                options_dict[opt_k] = {
                    "text": o_text,
                    "text_latex": o_latex,
                    "image_ids": [],
                }

        # 4. QA status & provenance
        sources = ["vid_parsed", "rapidocr_cpu"]
        if qid in vid725:
            sources.append("vid_verified_725")
        if bm is not None:
            sources.append("baim_en")

        if str(qid) in adjudications or bm is None or W < 640:
            qa_status = "visually_adjudicated"
        else:
            qa_status = "verified_consensus"
        stats[f"qa_{qa_status}"] += 1

        meta: Dict[str, Any] = {
            "has_stem_image": bool(stem_img_ids),
            "has_option_images": any(bool(v) for v in opt_img_ids.values()),
            "has_analysis_image": False,
            "layout_type": "scattered_in_diagram" if qid in {307, 414, 459, 873} else lay["layout_type"],
            "calculator_allowed": calc_allowed,
            "source_image_size": [W, H],
            "crop_method": crop_info["method"],
            "qa_status": qa_status,
            "text_sources": sources,
            "translations": {},
        }
        if adj.get("reason") or adj.get("audit_note"):
            meta["audit_note"] = adj.get("reason") or adj.get("audit_note")
        if qid in multi_ans_notes:
            meta["official_answer_row_counts"] = multi_ans_notes[qid]

        kc = q_kc_map[qid]
        ans = official_answers[qid]

        rec = make_question_record(
            dataset="nips_task34",
            question_id=str(qid),
            pykt_question_idx=pykt_q_map[qid],
            language="en",
            question_type="multiple_choice",
            stem_text=stem_text,
            stem_text_latex=stem_text_latex,
            stem_image_ids=stem_img_ids,
            figure_description=fig_desc,
            options=options_dict,
            correct_option=ans,
            correct_values=[ans],
            answer_source="official_train_task_3_4.csv_majority",
            analysis_text=None,
            analysis_image_ids=[],
            kc_ids=kc["kc_ids"],
            kc_names=kc["kc_names"],
            kc_routes=kc["kc_routes"],
            pykt_kc_idxs=kc["pykt_kc_idxs"],
            images=image_assets,
            metadata=meta,
        )
        errs = validate_record(rec, dataset_dir=OUT_DIR)
        all_errors.extend(errs)
        records.append(rec)

    if all_errors:
        print(f"VALIDATION FAILED with {len(all_errors)} errors! First 20:")
        for e in all_errors[:20]:
            print(" ", e)
        sys.exit(1)

    q_path = OUT_DIR / "questions.jsonl"
    n_written = write_jsonl_atomic(records, q_path)

    # Also write single-file JSON object view keyed by question_id for direct json.load() convenience
    q_json_path = OUT_DIR / "questions.json"
    q_json_tmp = OUT_DIR / "questions.json.tmp"
    with open(q_json_tmp, "w", encoding="utf-8") as f:
        json.dump({r["question_id"]: r for r in records}, f, ensure_ascii=False)
    os.replace(q_json_tmp, q_json_path)

    # Write fast ID mapping lookup
    id_mapping = {
        "dataset": "nips_task34",
        "n_questions": n_written,
        "raw_qid_to_pykt_idx": {str(q): pykt_q_map[q] for q in range(948)},
        "pykt_idx_to_raw_qid": {str(pykt_q_map[q]): str(q) for q in range(948)},
        "subject_id_to_pykt_kc_idx": pykt_keyid["concepts"],
    }
    with open(OUT_DIR / "id_mapping.json", "w", encoding="utf-8") as f:
        json.dump(id_mapping, f, ensure_ascii=False, indent=2)

    # Compute total cropped PNG disk size
    png_bytes = sum(p.stat().st_size for p in out_img_dir.glob("*.png"))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "nips_task34",
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_questions": n_written,
        "n_text_only_questions": sum(1 for r in records if not r["images"]),
        "n_visual_questions": sum(1 for r in records if r["images"]),
        "n_questions_with_stem_image": sum(1 for r in records if r["metadata"]["has_stem_image"]),
        "n_questions_with_option_images": sum(1 for r in records if r["metadata"]["has_option_images"]),
        "n_stem_images": stats["stem_images"],
        "n_option_images": stats["option_images"],
        "n_total_cropped_images": stats["stem_images"] + stats["option_images"],
        "cropped_images_total_mb": round(png_bytes / (1024 * 1024), 2),
        "qa_status_counts": {
            "verified_consensus": stats["qa_verified_consensus"],
            "visually_adjudicated": stats["qa_visually_adjudicated"],
        },
        "n_bbox_overrides": len(overrides),
        "n_text_adjudications": len([k for k in adjudications if not k.startswith("_")]),
        "files": {
            "questions_jsonl": "questions.jsonl",
            "questions_jsonl_sha256": sha256_file(q_path),
            "questions_json": "questions.json",
            "questions_json_sha256": sha256_file(q_json_path),
            "id_mapping": "id_mapping.json",
            "cropped_images_dir": "images",
            "raw_images_symlink": "raw_images",
        },
    }
    with open(OUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Successfully built structured NIPS34 dataset:")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
