"""Unified schema, validation, and I/O helpers for structured KT question datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = "1.0"

VALID_QUESTION_TYPES = {"multiple_choice", "fill_in_the_blank", "other"}
VALID_IMAGE_ROLES = {
    "stem_figure",
    "option_A",
    "option_B",
    "option_C",
    "option_D",
    "analysis_figure",
}
VALID_QA_STATUSES = {
    "official_native",
    "verified_consensus",
    "visually_adjudicated",
    "needs_review",
}


def make_image_asset(
    image_id: str,
    role: str,
    rel_path: str,
    width: int,
    height: int,
    source_rel_path: Optional[str] = None,
    bbox_xyxy: Optional[List[int]] = None,
    includes_option_markers: bool = False,
) -> Dict[str, Any]:
    if role not in VALID_IMAGE_ROLES:
        raise ValueError(f"Invalid image role: {role!r}")
    return {
        "image_id": image_id,
        "role": role,
        "rel_path": rel_path,
        "source_rel_path": source_rel_path,
        "bbox_xyxy": bbox_xyxy,
        "width": int(width),
        "height": int(height),
        "includes_option_markers": bool(includes_option_markers),
    }


def make_question_record(
    *,
    dataset: str,
    question_id: str,
    pykt_question_idx: Optional[int],
    language: str,
    question_type: str,
    stem_text: str,
    stem_text_latex: str,
    stem_image_ids: List[str],
    figure_description: Optional[str],
    options: Optional[Dict[str, Dict[str, Any]]],
    correct_option: Optional[str],
    correct_values: List[str],
    answer_source: str,
    analysis_text: Optional[str],
    analysis_image_ids: List[str],
    kc_ids: List[Any],
    kc_names: List[str],
    kc_routes: List[str],
    pykt_kc_idxs: List[int],
    images: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    if question_type not in VALID_QUESTION_TYPES:
        raise ValueError(f"Invalid question_type: {question_type!r}")
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "question_id": str(question_id),
        "pykt_question_idx": pykt_question_idx,
        "language": language,
        "question_type": question_type,
        "stem": {
            "text": stem_text,
            "text_latex": stem_text_latex,
            "image_ids": list(stem_image_ids),
            "figure_description": figure_description,
        },
        "options": options,
        "answer": {
            "correct_option": correct_option,
            "correct_values": list(correct_values),
            "source": answer_source,
        },
        "analysis": {
            "text": analysis_text,
            "image_ids": list(analysis_image_ids),
        },
        "knowledge_components": {
            "kc_ids": list(kc_ids),
            "kc_names": list(kc_names),
            "kc_routes": list(kc_routes),
            "pykt_kc_idxs": list(pykt_kc_idxs),
        },
        "images": list(images),
        "metadata": dict(metadata),
    }


def validate_record(record: Dict[str, Any], dataset_dir: Optional[Path] = None) -> List[str]:
    """Return a list of schema/integrity error messages (empty list means valid)."""
    errors: List[str] = []
    qid = record.get("question_id", "<missing>")

    for key in (
        "schema_version",
        "dataset",
        "question_id",
        "language",
        "question_type",
        "stem",
        "options",
        "answer",
        "analysis",
        "knowledge_components",
        "images",
        "metadata",
    ):
        if key not in record:
            errors.append(f"qid={qid}: missing top-level key {key!r}")

    if errors:
        return errors

    if record["question_type"] not in VALID_QUESTION_TYPES:
        errors.append(f"qid={qid}: invalid question_type {record['question_type']!r}")

    stem = record["stem"]
    if not isinstance(stem.get("text"), str) or not stem["text"].strip():
        if not stem.get("image_ids"):
            errors.append(f"qid={qid}: empty stem text and no stem images")
    if not isinstance(stem.get("text_latex"), str):
        errors.append(f"qid={qid}: stem.text_latex must be str")

    # Detect accidental JSON escape corruption (\t, \r, \f, \b) in LaTeX strings
    def _check_ctrl(label: str, val: Optional[str]) -> None:
        if not val:
            return
        for ch, name in [("\t", "TAB"), ("\r", "CR"), ("\f", "FF"), ("\b", "BS")]:
            if ch in val:
                errors.append(f"qid={qid}: control char {name} found in {label}: {val[:60]!r}")

    _check_ctrl("stem.text", stem.get("text"))
    _check_ctrl("stem.text_latex", stem.get("text_latex"))

    options = record["options"]
    if record["question_type"] == "multiple_choice":
        if not isinstance(options, dict) or not options:
            errors.append(f"qid={qid}: multiple_choice must have non-empty options dict")
        else:
            for opt_k, opt_v in options.items():
                if not isinstance(opt_v, dict):
                    errors.append(f"qid={qid}: option {opt_k} must be dict")
                    continue
                _check_ctrl(f"options.{opt_k}.text", opt_v.get("text"))
                _check_ctrl(f"options.{opt_k}.text_latex", opt_v.get("text_latex"))
                if not (opt_v.get("text") or "").strip() and not opt_v.get("image_ids"):
                    errors.append(f"qid={qid}: option {opt_k} has neither text nor image")

    # Validate image asset references
    img_by_id: Dict[str, Dict[str, Any]] = {}
    for asset in record["images"]:
        iid = asset.get("image_id")
        if not iid:
            errors.append(f"qid={qid}: image asset missing image_id")
            continue
        if iid in img_by_id:
            errors.append(f"qid={qid}: duplicate image_id {iid!r}")
        img_by_id[iid] = asset
        if asset.get("role") not in VALID_IMAGE_ROLES:
            errors.append(f"qid={qid}: invalid image role {asset.get('role')!r}")
        if asset.get("width", 0) <= 0 or asset.get("height", 0) <= 0:
            errors.append(f"qid={qid}: invalid dimensions for {iid}")
        if dataset_dir is not None:
            p = dataset_dir / asset["rel_path"]
            if not p.exists():
                errors.append(f"qid={qid}: image path does not exist: {p}")

    referenced_ids = list(stem.get("image_ids", [])) + list(record["analysis"].get("image_ids", []))
    if isinstance(options, dict):
        for opt_v in options.values():
            if isinstance(opt_v, dict):
                referenced_ids.extend(opt_v.get("image_ids", []))

    for ref in referenced_ids:
        if ref not in img_by_id:
            errors.append(f"qid={qid}: referenced image_id {ref!r} not in images list")
    for iid in img_by_id:
        if iid not in referenced_ids:
            errors.append(f"qid={qid}: unreferenced image_id {iid!r} in images list")

    qa_status = record["metadata"].get("qa_status")
    if qa_status not in VALID_QA_STATUSES:
        errors.append(f"qid={qid}: invalid qa_status {qa_status!r}")

    return errors


def write_jsonl_atomic(records: Iterable[Dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    count = 0
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp_path, out_path)
    return count


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
