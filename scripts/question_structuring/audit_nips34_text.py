"""Multi-source text normalization, cross-verification, and discrepancy auditing for NIPS34 (948 items).

Cross-checks:
  1. VID parsed (948/948, GPT-5.5 parsed)
  2. VID manually verified subset (vid_items.csv, 725/948)
  3. BAIM English (886/948, LaTeX-rich, after repairing JSON control-char escapes)
  4. RapidOCR CPU (948/948, independent OCR check on numbers/options)
  5. Official train_task_3_4.csv (authoritative CorrectAnswer)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


RAW_BASE = Path("/data/raw_datasets/nips2020_eedi")
COMM_DIR = RAW_BASE / "community_text"
RAPIDOCR_PATH = Path("/data/structured_datasets/nips_task34/cache/rapidocr_raw.json")
LAYOUT_PATH = Path("/data/structured_datasets/nips_task34/cache/layout_v2.json")
OUT_AUDIT_PATH = Path("/data/structured_datasets/nips_task34/cache/text_audit_v1.json")


def repair_baim_escapes(s: str) -> str:
    """Repair JSON control-char corruption in BAIM LaTeX (e.g. \\text -> <TAB>ext, \\frac -> <FF>rac)."""
    if not s:
        return s
    # \t (0x09) before LaTeX commands starting with t
    s = re.sub(r"\t(?=(?:ext|imes|heta|riangle|o\b|an\b|frac|iny|op|ilde|au))", r"\\t", s)
    s = s.replace("\t", " ")
    # \f (0x0c) before frac / forall
    s = re.sub(r"\f(?=(?:rac|orall))", r"\\f", s)
    s = s.replace("\f", " ")
    # \r (0x0d) before right / rangle / rho
    s = re.sub(r"\r(?=(?:ight|angle|ho))", r"\\r", s)
    s = s.replace("\r", " ")
    # \x08 (backspace) before bar / begin / boxed / beta / big
    s = re.sub(r"\x08(?=(?:ar|egin|oxed|eta|ig|inom|ullet))", r"\\b", s)
    s = s.replace("\x08", "")
    # Also collapse double-escaped \\\\text -> \\text when inside $$...$$
    s = s.replace("\\\\text", "\\text")
    return s


_SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ", "0123456789+-=()n")
_SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎", "0123456789+-=()")
_FRAC_UNICODE = {
    "½": "1/2",
    "⅓": "1/3",
    "⅔": "2/3",
    "¼": "1/4",
    "¾": "3/4",
    "⅕": "1/5",
    "⅖": "2/5",
    "⅗": "3/5",
    "⅘": "4/5",
    "⅙": "1/6",
    "⅚": "5/6",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}


def canonical_compare_str(s: str) -> str:
    """Deep-normalize a math/English string so LaTeX vs Unicode formatting differences collapse,
    while genuine numeric, sign, variable, or word differences are strictly preserved."""
    if not s:
        return ""
    s = repair_baim_escapes(s)
    # Strip math delimiters
    s = s.replace("$$", "").replace("$", "").replace(r"\(", "").replace(r"\)", "")
    # Normalize pmatrix / column vectors: \begin{pmatrix} a \\ b \end{pmatrix} -> (a,b)
    s = re.sub(
        r"\\begin\{pmatrix\}\s*([^\\]+?)\s*\\\\?\s*([^\\]+?)\s*\\end\{pmatrix\}",
        r"(\1,\2)",
        s,
    )
    # Normalize newline column vectors like "(-3\n-9)" -> "(-3,-9)"
    s = re.sub(r"\(\s*([−\-]?\d+(?:\.\d+)?)\s*\n\s*([−\-]?\d+(?:\.\d+)?)\s*\)", r"(\1,\2)", s)
    # Normalize mixed fractions: "1\frac{3}{4}" and "1 3/4" -> "1+3/4"
    s = re.sub(r"(\d)\s*\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1+\2/\3", s)
    s = re.sub(r"(\d)\s+(\d+/\d+)", r"\1+\2", s)
    # Common LaTeX commands -> canonical symbols
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\left|\\right|\\,|\\;|\\:|\\!|\\quad|\\qquad|\\ ", " ", s)
    # Ordinal superscripts like 1ˢᵗ 2ⁿᵈ 3ʳᵈ 4ᵗʰ
    for a, b in [("ˢᵗ", "st"), ("ⁿᵈ", "nd"), ("ʳᵈ", "rd"), ("ᵗʰ", "th")]:
        s = s.replace(a, b)
    # Thousands separators in numbers: 100,000 or 100 000 -> 100000
    s = re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", s)
    # \frac{a}{b} or \dfrac{a}{b} -> (a)/(b) or a/b
    for _ in range(3):
        s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
        s = re.sub(r"\\[dt]?frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\1/\2", s)
    # \sqrt{x} -> sqrt(x)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("√", "sqrt")
    # Operators & symbols
    replacements = [
        (r"\times", "*"),
        (r"\cdot", "*"),
        ("×", "*"),
        ("·", "*"),
        (r"\div", "/"),
        ("÷", "/"),
        ("⁄", "/"),
        ("−", "-"),
        ("–", "-"),
        ("—", "-"),
        (r"\pm", "+-"),
        ("±", "+-"),
        (r"\leq", "<="),
        (r"\le", "<="),
        ("≤", "<="),
        (r"\geq", ">="),
        (r"\ge", ">="),
        ("≥", ">="),
        (r"\neq", "!="),
        (r"\ne", "!="),
        ("≠", "!="),
        (r"\approx", "~="),
        ("≈", "~="),
        (r"\pi", "pi"),
        ("π", "pi"),
        (r"\angle", "angle"),
        ("∠", "angle"),
        (r"\triangle", "triangle"),
        (r"^\circ", "deg"),
        (r"^{\circ}", "deg"),
        (r"\circ", "deg"),
        ("°", "deg"),
        (r"\pounds", "£"),
        (r"\£", "£"),
        (r"\%", "%"),
        (r"\square", "[box]"),
        (r"\Box", "[box]"),
        ("□", "[box]"),
        ("☐", "[box]"),
        ("___", "[box]"),
        ("__", "[box]"),
        ("…", "..."),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
        ("∶", ":"),
    ]
    for a, b in replacements:
        s = s.replace(a, b)
    for uf, ascii_f in _FRAC_UNICODE.items():
        s = s.replace(uf, ascii_f)
    # Superscripts like ^{2} or ² -> ^2
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    # Convert unicode superscripts preceded by base to ^...
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ]+)", lambda m: "^" + m.group(1).translate(_SUP_MAP), s)
    s = s.translate(_SUB_MAP)
    # Collapse braces around single tokens
    s = s.replace("{", "").replace("}", "")
    # Normalize spaces and case
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    # Normalize spacing around math punctuation/operators
    s = re.sub(r"\s*([=+\-*/(),:;?!<>^])\s*", r"\1", s)
    # Normalize trailing period / question mark differences gently? Keep ? but strip trailing .
    s = s.rstrip(".")
    return s


def parse_vid_items_csv(path: Path) -> Dict[int, Dict[str, Any]]:
    """Parse vid_items.csv (725 manually verified items) into stem + options dict."""
    out: Dict[int, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = int(row["QuestionId"])
            txt = row["text"]
            # Format: stem  (A) ...  (B) ...  (C) ...  (D) ...
            m = re.search(r"\s*\(A\)\s*(.*?)\s+\(B\)\s*(.*?)\s+\(C\)\s*(.*?)\s+\(D\)\s*(.*)\Z", txt, flags=re.S)
            if m:
                stem = txt[: m.start()].strip()
                opts = {
                    "A": m.group(1).strip(),
                    "B": m.group(2).strip(),
                    "C": m.group(3).strip(),
                    "D": m.group(4).strip(),
                }
            else:
                stem = txt.strip()
                opts = {}
            out[qid] = {
                "stem": stem,
                "options": opts,
                "visual_description": row.get("visual_description", ""),
                "raw_text": txt,
            }
    return out


def parse_baim_options(opt_obj: Any) -> Dict[str, str]:
    """Normalize BAIM options dict {'A': ..., 'B': ...} (or list) and repair control-char escapes."""
    res: Dict[str, str] = {}
    if isinstance(opt_obj, dict):
        for ch in "ABCD":
            if ch in opt_obj:
                res[ch] = repair_baim_escapes(str(opt_obj[ch])).strip()
        return res
    for idx, item in enumerate(opt_obj or []):
        item = repair_baim_escapes(str(item)).strip()
        m = re.match(r"^([A-D])\s*[:.)]\s*(.*)$", item, flags=re.S)
        if m:
            res[m.group(1)] = m.group(2).strip()
        else:
            res["ABCD"[idx]] = item
    return res


def strip_baim_img_tokens(s: str) -> str:
    return re.sub(r"\s*question_\d+-image_\d+\s*", " ", s).strip()


def is_visual_option_text(s: str) -> bool:
    s_l = s.lower().strip()
    if s_l.startswith("[image:") or s_l.startswith("[diagram"):
        return True
    if any(k in s_l for k in ["[image", "shaded", "diagram", "graph showing", "triangle with", "trapezium", "number line", "arrows", "clock showing", "net of", "grid showing"]):
        return True
    return False


def main() -> None:
    vid_list = json.load(open(COMM_DIR / "vid_question_parsed.json", encoding="utf-8"))
    vid_map = {int(x["question_id"]): x for x in vid_list}
    vid725 = parse_vid_items_csv(COMM_DIR / "vid_items.csv")
    baim_raw = json.load(open(COMM_DIR / "baim_question_en.json", encoding="utf-8"))
    baim_map = {int(k): v for k, v in baim_raw.items()}
    rapid = json.load(open(RAPIDOCR_PATH, encoding="utf-8"))["items"]
    layout = json.load(open(LAYOUT_PATH, encoding="utf-8"))

    # 1. Check vid_question_parsed vs vid_items.csv (725 manually verified)
    vid_vs_725_diffs = []
    for qid, v7 in sorted(vid725.items()):
        vp = vid_map[qid]
        stem_eq = canonical_compare_str(vp["question"]) == canonical_compare_str(v7["stem"])
        opt_diffs = []
        for ch in "ABCD":
            o1 = vp["choices"].get(ch, "")
            o2 = v7["options"].get(ch, "")
            if canonical_compare_str(o1) != canonical_compare_str(o2):
                opt_diffs.append((ch, o1, o2))
        if not stem_eq or opt_diffs:
            vid_vs_725_diffs.append(
                {
                    "qid": qid,
                    "stem_eq": stem_eq,
                    "vp_q": vp["question"],
                    "v7_q": v7["stem"],
                    "opt_diffs": opt_diffs,
                }
            )

    # 2. Check BAIM vs VID (all 886 overlapping)
    baim_missing = sorted(set(range(948)) - set(baim_map.keys()))
    opt_real_diffs = []
    stem_real_diffs = []
    visual_option_candidates = set()
    baim_escape_fixed = []

    for qid in range(948):
        vp = vid_map[qid]
        for ch in "ABCD":
            if "[image:" in vp["choices"].get(ch, "").lower():
                visual_option_candidates.add(qid)
        if qid not in baim_map:
            continue
        bm = baim_map[qid]
        raw_q = bm.get("content", "") or ""
        raw_opts = bm.get("options", {}) or {}
        raw_opt_vals = list(raw_opts.values()) if isinstance(raw_opts, dict) else list(raw_opts)
        if any(c in raw_q for c in ("\t", "\r", "\f", "\x08")) or any(
            any(c in str(o) for c in ("\t", "\r", "\f", "\x08")) for o in raw_opt_vals
        ):
            baim_escape_fixed.append(qid)
        bm_q = strip_baim_img_tokens(repair_baim_escapes(raw_q)).strip()
        bm_opts = parse_baim_options(raw_opts)

        # Compare options
        od = []
        for ch in "ABCD":
            vo = vp["choices"].get(ch, "")
            bo = bm_opts.get(ch, "")
            if canonical_compare_str(vo) != canonical_compare_str(bo):
                od.append({"opt": ch, "vid": vo, "baim": bo, "v725": vid725.get(qid, {}).get("options", {}).get(ch)})
        if od:
            # Check if this is purely a visual-option description diff
            all_vis = all(
                is_visual_option_text(x["vid"]) or is_visual_option_text(x["baim"])
                for x in od
            )
            if all_vis:
                visual_option_candidates.add(qid)
            else:
                opt_real_diffs.append({"qid": qid, "in_v725": qid in vid725, "diffs": od})

        # Compare stem
        vq = vp["question"].strip()
        if canonical_compare_str(vq) != canonical_compare_str(bm_q):
            stem_real_diffs.append(
                {
                    "qid": qid,
                    "in_v725": qid in vid725,
                    "has_figure": vp["has_figure"],
                    "vid": vq,
                    "baim": bm_q,
                    "v725": vid725.get(qid, {}).get("stem"),
                }
            )

    # 3. Also check RapidOCR digit/token sanity check on consensus items & low-res items
    low_res_qids = [int(k) for k, v in layout.items() if v["width"] < 640]
    rapid_digit_flags = []
    for qid in range(948):
        vp = vid_map[qid]
        # Extract all multi-digit numbers (>=2 digits) from RapidOCR (excluding header/footer '2018')
        r_boxes = rapid[str(qid)]["boxes"]
        H = layout[str(qid)]["height"]
        y_top, y_bot = layout[str(qid)]["y_top"], layout[str(qid)]["y_bot"]
        mid_texts = [
            b["text"]
            for b in r_boxes
            if b["bbox_xyxy"][1] >= y_top - 4 and b["bbox_xyxy"][3] <= y_bot + 4 and b["score"] >= 0.88
        ]
        # Check if VID has any multi-digit number in options that NEVER appears in RapidOCR (only when not has_figure and not visual options)
        if not vp["has_figure"] and qid not in visual_option_candidates:
            r_joined = " ".join(mid_texts)
            r_nums = set(re.findall(r"\b\d{2,}\b", r_joined))
            v_joined = vp["question"] + " " + " ".join(vp["choices"].values())
            v_nums = set(re.findall(r"\b\d{2,}\b", v_joined))
            extra_r = r_nums - v_nums
            if extra_r and qid not in baim_map:
                rapid_digit_flags.append({"qid": qid, "extra_rapid_nums": sorted(extra_r), "vid_nums": sorted(v_nums)})

    summary = {
        "n_total": 948,
        "n_baim": len(baim_map),
        "n_baim_missing": len(baim_missing),
        "baim_missing_qids": baim_missing,
        "baim_escape_fixed_count": len(baim_escape_fixed),
        "baim_escape_fixed_qids": baim_escape_fixed,
        "n_vid725": len(vid725),
        "n_vid_vs_725_diffs": len(vid_vs_725_diffs),
        "n_visual_option_candidates": len(visual_option_candidates),
        "visual_option_candidate_qids": sorted(visual_option_candidates),
        "n_opt_real_diffs": len(opt_real_diffs),
        "n_stem_real_diffs": len(stem_real_diffs),
        "n_low_res": len(low_res_qids),
        "low_res_qids": sorted(low_res_qids),
        "n_rapid_digit_flags": len(rapid_digit_flags),
        "vid_vs_725_diffs": vid_vs_725_diffs,
        "opt_real_diffs": opt_real_diffs,
        "stem_real_diffs": stem_real_diffs,
        "rapid_digit_flags": rapid_digit_flags,
    }
    OUT_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== NIPS34 Multi-Source Text Audit Summary ===")
    for k in [
        "n_total",
        "n_baim",
        "n_baim_missing",
        "baim_escape_fixed_count",
        "n_vid725",
        "n_vid_vs_725_diffs",
        "n_visual_option_candidates",
        "n_opt_real_diffs",
        "n_stem_real_diffs",
        "n_low_res",
        "n_rapid_digit_flags",
    ]:
        print(f"  {k}: {summary[k]}")
    print("\nVisual option candidates:", sorted(visual_option_candidates))
    print("\nSample vid_vs_725_diffs (first 10):")
    for x in vid_vs_725_diffs[:10]:
        print(" ", x)
    print("\nAll opt_real_diffs:")
    for x in opt_real_diffs:
        print(" ", x["qid"], "v725=", x["in_v725"], [(d["opt"], d["vid"], "||", d["baim"]) for d in x["diffs"]])


if __name__ == "__main__":
    main()
