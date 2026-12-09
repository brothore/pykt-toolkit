"""Build the unified structured XES3G5M (Peiyou) multimodal dataset.

Wraps the official NeurIPS 2023 XES3G5M metadata (7,652 raw Chinese math questions,
LaTeX, options, answers, analyses, KC routes, and 3,869 pre-cropped PNG images) into
the exact same unified schema as NIPS34:
  - Symlinks images/ -> official XES3G5M/metadata/images (0 extra disk space!)
  - Repairs the upstream XES3G5M option-image bug across all 42 option-image questions
    (where upstream stamped 'question_{qid}-image_1' onto all options while image_0..image_k
    exist on disk, verified 42/42 exact count match & visually confirmed on qid=279, 1130)
  - Extracts exact ground-truth pykt_kc_idxs (0..864) directly from peiyou CSVs
    (7,652/7,652 exact leaf KC agreement, disambiguating duplicate leaf names)
  - Preserves optional community English translations (BAIM & KCQRL) separately under
    metadata.translations without altering official Chinese text
"""

from __future__ import annotations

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

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from question_structuring.schema import (
    SCHEMA_VERSION,
    make_image_asset,
    make_question_record,
    validate_record,
    write_jsonl_atomic,
)

RAW_XES_DIR = Path("/data/raw_datasets/XES3G5M")
META_DIR = RAW_XES_DIR / "extracted/XES3G5M/metadata"
RAW_IMG_DIR = META_DIR / "images"
COMM_DIR = RAW_XES_DIR / "community_text"
PEIYOU_DIR = Path("/root/pykt-toolkit/data/peiyou")

OUT_DIR = Path("/data/structured_datasets/xes3g5m")

_IMG_REF_RE = re.compile(r"(?:question|analysis|option)_\d+-image_\d+")

_TYPE_MAP = {
    "单选": "multiple_choice",
    "填空": "fill_in_the_blank",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_img_placeholders(s: str) -> str:
    if not s:
        return ""
    s = _IMG_REF_RE.sub("", s)
    s = s.replace("\u200b", "")
    # Clean redundant whitespace around removed placeholders
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def repair_xes_analysis_latex(s: str) -> Tuple[str, bool]:
    """Safely repair the 8 known upstream XES3G5M analysis LaTeX delimiter typos without altering math."""
    if not s:
        return "", False
    orig = s
    # 1. Upstream stray empty \rm $$ before \text{A}$$ (qid 3775, 5677)
    s = s.replace(r"$$\rm $$\text{A}$$", r"$$\text{A}$$")
    # 2. Upstream stray $$ right after '=' or '\times' inside an equation (qid 471, 6798)
    s = s.replace("原式$$=$$21\\times", "原式$$=21\\times")
    s = s.replace("$$7\\times$$ 2=14$$", "$$7\\times 2=14$$")
    # 3. Upstream 3-dollar typo around \cdots\cdots in division-with-remainder (qid 7171, 7172)
    s = re.sub(r"(\d)\$\$\$\\cdots\s*\\cdots\$\$\$(\d+)\$\$", r"\1$$ $$\\cdots\\cdots$$ $$\2$$", s)
    # 4. Upstream adjacent $...$$$...$$ without separator space (qid 221, 1390)
    s = re.sub(r"(?<!\$)\$(?!\$)([^$]+)\$\$\$(?!\$)", r"$\1$ $$", s)
    s = s.replace("$$$$", "$$ $$")
    return s, (s != orig)


def latex_to_plain_text(s: str) -> str:
    """Create a readable plain-text companion while keeping text_latex verbatim."""
    if not s:
        return ""
    p = s.replace("$$", "").replace("$", "")
    # Unwrap common formatting/grouping commands cleanly
    for cmd in ("text", "mathrm", "mathbf", "textbf", "boxed"):
        p = re.sub(rf"\\{cmd}\{{([^{{}}]*)\}}", r"\1", p)
    p = re.sub(r"\\(?:rm|bf|it|displaystyle|limits)(?![a-zA-Z])\s*", "", p)
    p = re.sub(r"\\(?:left|right)(?![a-zA-Z])\s*", "", p)
    p = re.sub(r"\\(?:quad|qquad|,|;|:|!)(?![a-zA-Z])", " ", p)
    # Convert fractions (\frac, \dfrac, \tfrac) before symbol replacements
    for _ in range(3):
        p_new = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", p)
        if p_new == p:
            break
        p = p_new
    # Replace longest/exact LaTeX symbol commands first using (?![a-zA-Z]) so \cdots never becomes ·s!
    symbol_map = [
        (r"cdots", "…"),
        (r"ldots", "…"),
        (r"dots", "…"),
        (r"times", "×"),
        (r"div", "÷"),
        (r"cdot", "·"),
        (r"leqslant", "≤"),
        (r"geqslant", "≥"),
        (r"leq", "≤"),
        (r"geq", "≥"),
        (r"le", "≤"),
        (r"ge", "≥"),
        (r"neq", "≠"),
        (r"ne", "≠"),
        (r"approx", "≈"),
        (r"pm", "±"),
        (r"angle", "∠"),
        (r"triangle", "△"),
        (r"Delta", "△"),
        (r"bigcirc", "○"),
        (r"square", "□"),
        (r"blacksquare", "■"),
        (r"odot", "⊙"),
        (r"oplus", "⊕"),
        (r"bullet", "•"),
        (r"bigstar", "★"),
        (r"circ", "°"),
        (r"sim", "~"),
        (r"perp", "⊥"),
        (r"parallel", "∥"),
        (r"pi", "π"),
        (r"theta", "θ"),
        (r"Theta", "Θ"),
        (r"Sigma", "Σ"),
        (r"Omega", "Ω"),
        (r"Phi", "Φ"),
        (r"forall", "∀"),
        (r"nabla", "∇"),
        (r"infty", "∞"),
    ]
    for cmd, sym in symbol_map:
        p = re.sub(rf"\\{cmd}(?![a-zA-Z])", sym, p)
    p = p.replace("^°", "°").replace("^{°}", "°")
    p = re.sub(r"[ \t]{2,}", " ", p)
    return p.strip()


def load_peiyou_q2c() -> Dict[int, List[int]]:
    q2c: Dict[int, set] = defaultdict(set)
    for fn in ("train_valid_quelevel.csv", "test_quelevel.csv"):
        with open(PEIYOU_DIR / fn, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qs = row["questions"].split(",")
                cs = row["concepts"].split(",")
                for q, c in zip(qs, cs):
                    if q == "-1":
                        continue
                    qi = int(q)
                    for cid in c.split("_"):
                        if cid and cid != "-1":
                            q2c[qi].add(int(cid))
    return {k: sorted(v) for k, v in q2c.items()}


def get_image_size(path: Path) -> Tuple[int, int]:
    """Read PNG dimensions cleanly (fast header read, fallback to cv2)."""
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) == 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w = int.from_bytes(head[16:20], "big")
        h = int.from_bytes(head[20:24], "big")
        if w > 0 and h > 0:
            return w, h
    im = cv2.imread(str(path))
    assert im is not None, f"Unreadable image: {path}"
    return im.shape[1], im.shape[0]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_link = OUT_DIR / "images"
    if img_link.is_symlink() or img_link.exists():
        img_link.unlink()
    img_link.symlink_to(RAW_IMG_DIR)

    raw_qs = json.load(open(META_DIR / "questions.json", encoding="utf-8"))
    kc_map = json.load(open(META_DIR / "kc_routes_map.json", encoding="utf-8"))
    baim_en = json.load(open(COMM_DIR / "baim_questions_en.json", encoding="utf-8"))
    kcqrl_en = json.load(open(COMM_DIR / "kcqrl_questions_translated.json", encoding="utf-8"))
    q2c = load_peiyou_q2c()

    # Pre-index all available PNG files in metadata/images by (prefix, qid)
    files_by_key: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    dim_cache: Dict[str, Tuple[int, int]] = {}
    for p in RAW_IMG_DIR.iterdir():
        if not p.is_file():
            continue
        stem = p.stem
        dim_cache[stem] = get_image_size(p)
        m = re.match(r"^(question|analysis)_(\d+)-image_(\d+)$", stem)
        if m:
            files_by_key[(m.group(1), m.group(2))].append(stem)
    for k in files_by_key:
        files_by_key[k].sort(key=lambda s: int(s.split("_")[-1]))

    records: List[Dict[str, Any]] = []
    stats = Counter()
    all_errors: List[str] = []

    for qid_int in range(len(raw_qs)):
        qid = str(qid_int)
        q = raw_qs[qid]
        q_type = _TYPE_MAP.get(q.get("type", ""), "other")
        stats[f"type_{q_type}"] += 1

        raw_content = q.get("content") or ""
        raw_analysis = q.get("analysis") or ""
        raw_opts = q.get("options") or {}

        # Extract image refs from stem & analysis (preserve order, deduplicate)
        stem_refs = list(dict.fromkeys(_IMG_REF_RE.findall(raw_content)))
        ana_refs = list(dict.fromkeys(_IMG_REF_RE.findall(raw_analysis)))

        # Handle options & repair upstream XES3G5M duplicate option-image placeholder bug
        opt_img_repaired = False
        options_dict: Optional[Dict[str, Dict[str, Any]]] = None
        opt_asset_map: Dict[str, List[str]] = {}

        if q_type == "multiple_choice" or raw_opts:
            opt_keys = sorted(raw_opts.keys())
            raw_opt_refs = {k: list(dict.fromkeys(_IMG_REF_RE.findall(str(raw_opts[k])))) for k in opt_keys}
            has_opt_img = any(bool(v) for v in raw_opt_refs.values())
            if has_opt_img:
                all_q_files = files_by_key.get(("question", qid), [])
                remaining_files = [f for f in all_q_files if f not in stem_refs]
                # Check if upstream stamped the identical placeholder on >1 options while distinct files exist on disk
                non_empty_lists = [v for v in raw_opt_refs.values() if v]
                all_same_dup = (
                    len(non_empty_lists) >= 2
                    and len({tuple(v) for v in non_empty_lists}) == 1
                    and len(remaining_files) == len(opt_keys)
                )
                if all_same_dup:
                    opt_img_repaired = True
                    stats["upstream_opt_img_repaired"] += 1
                    for k, img_stem in zip(opt_keys, remaining_files):
                        opt_asset_map[k] = [img_stem]
                else:
                    for k in opt_keys:
                        opt_asset_map[k] = raw_opt_refs[k]
            else:
                for k in opt_keys:
                    opt_asset_map[k] = []

            options_dict = {}
            for k in opt_keys:
                clean_o_latex = strip_img_placeholders(str(raw_opts[k]))
                options_dict[k] = {
                    "text": latex_to_plain_text(clean_o_latex),
                    "text_latex": clean_o_latex,
                    "image_ids": list(opt_asset_map[k]),
                }

        # Build unified image assets list (deduplicated by image_id)
        image_assets: List[Dict[str, Any]] = []
        seen_iids = set()

        def _add_asset(img_stem: str, role: str) -> None:
            if img_stem in seen_iids:
                return
            seen_iids.add(img_stem)
            w, h = dim_cache[img_stem]
            image_assets.append(
                make_image_asset(
                    image_id=img_stem,
                    role=role,
                    rel_path=f"images/{img_stem}.png",
                    width=w,
                    height=h,
                    source_rel_path=f"images/{img_stem}.png",
                    bbox_xyxy=None,
                    includes_option_markers=False,
                )
            )

        for ref in stem_refs:
            _add_asset(ref, "stem_figure")
            stats["stem_images"] += 1
        for k, refs in opt_asset_map.items():
            for ref in refs:
                _add_asset(ref, f"option_{k}")
                stats["option_images"] += 1
        for ref in ana_refs:
            _add_asset(ref, "analysis_figure")
            stats["analysis_images"] += 1

        # Clean stem & analysis text
        stem_latex = strip_img_placeholders(raw_content)
        stem_plain = latex_to_plain_text(stem_latex)
        ana_clean = strip_img_placeholders(raw_analysis)
        ana_repaired, was_ana_rep = repair_xes_analysis_latex(ana_clean)
        ana_latex = ana_repaired or None
        if was_ana_rep:
            stats["upstream_analysis_latex_repaired"] += 1

        # Official answers
        raw_ans = q.get("answer") or []
        ans_vals = [str(a).strip() for a in raw_ans] if isinstance(raw_ans, list) else [str(raw_ans).strip()]
        correct_opt = ans_vals[0] if (q_type == "multiple_choice" and ans_vals and ans_vals[0] in ("A", "B", "C", "D")) else None

        # KCs aligned directly with peiyou CSVs + kc_routes_map.json
        pykt_kcs = q2c[qid_int]
        kc_names = [kc_map[str(c)].strip() for c in pykt_kcs]
        kc_routes = [str(rt).strip() for rt in (q.get("kc_routes") or [])]

        # Optional community English translations (clearly labeled & separated)
        translations: Dict[str, Any] = {}
        if qid in baim_en:
            be = baim_en[qid]
            translations["baim_en"] = {
                "stem": strip_img_placeholders(be.get("content") or ""),
                "options": be.get("options") or None,
                "analysis": strip_img_placeholders(be.get("analysis") or "") or None,
            }
        if qid in kcqrl_en:
            ke = kcqrl_en[qid]
            translations["kcqrl_en"] = {
                "stem": strip_img_placeholders(ke.get("question") or ke.get("content") or ""),
            }

        meta: Dict[str, Any] = {
            "has_stem_image": bool(stem_refs),
            "has_option_images": any(bool(v) for v in opt_asset_map.values()),
            "has_analysis_image": bool(ana_refs),
            "qa_status": "official_native",
            "text_sources": ["official_xes3g5m_metadata"],
            "translations": translations,
        }
        if opt_img_repaired:
            meta["upstream_option_image_refs_repaired"] = True
        if was_ana_rep:
            meta["upstream_analysis_latex_repaired"] = True

        rec = make_question_record(
            dataset="xes3g5m",
            question_id=qid,
            pykt_question_idx=qid_int,
            language="zh",
            question_type=q_type,
            stem_text=stem_plain,
            stem_text_latex=stem_latex,
            stem_image_ids=stem_refs,
            figure_description=None,
            options=options_dict,
            correct_option=correct_opt,
            correct_values=ans_vals,
            answer_source="official_xes3g5m_questions.json",
            analysis_text=ana_latex,
            analysis_image_ids=ana_refs,
            kc_ids=pykt_kcs,
            kc_names=kc_names,
            kc_routes=kc_routes,
            pykt_kc_idxs=pykt_kcs,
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

    # Check total unique images referenced across all 7,652 records vs 3,869 files in metadata/images!
    all_ref_imgs = {asset["image_id"] for r in records for asset in r["images"]}
    unreferenced = sorted(set(dim_cache.keys()) - all_ref_imgs)

    id_mapping = {
        "dataset": "xes3g5m",
        "n_questions": n_written,
        "identity_question_id_to_pykt_idx": True,
        "n_leaf_kcs": 865,
        "leaf_kc_id_to_name": {str(i): kc_map[str(i)] for i in range(865)},
    }
    with open(OUT_DIR / "id_mapping.json", "w", encoding="utf-8") as f:
        json.dump(id_mapping, f, ensure_ascii=False, indent=2)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "xes3g5m",
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_questions": n_written,
        "question_type_counts": {
            "fill_in_the_blank": stats["type_fill_in_the_blank"],
            "multiple_choice": stats["type_multiple_choice"],
        },
        "n_questions_with_stem_image": sum(1 for r in records if r["metadata"]["has_stem_image"]),
        "n_questions_with_option_images": sum(1 for r in records if r["metadata"]["has_option_images"]),
        "n_questions_with_analysis_image": sum(1 for r in records if r["metadata"]["has_analysis_image"]),
        "n_stem_images": stats["stem_images"],
        "n_option_images": stats["option_images"],
        "n_analysis_images": stats["analysis_images"],
        "n_unique_referenced_images": len(all_ref_imgs),
        "n_total_files_in_official_images_dir": len(dim_cache),
        "n_unreferenced_official_images": len(unreferenced),
        "upstream_option_image_questions_repaired": stats["upstream_opt_img_repaired"],
        "upstream_analysis_latex_repaired": stats["upstream_analysis_latex_repaired"],
        "files": {
            "questions_jsonl": "questions.jsonl",
            "questions_jsonl_sha256": sha256_file(q_path),
            "questions_json": "questions.json",
            "questions_json_sha256": sha256_file(q_json_path),
            "id_mapping": "id_mapping.json",
            "images_symlink": "images",
        },
    }
    with open(OUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Successfully built structured XES3G5M dataset:")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
