"""Unit and dataset-integrity tests for the multimodal question structuring pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from question_structuring.audit_nips34_text import canonical_compare_str, repair_baim_escapes
from question_structuring.build_nips34 import unicode_math_to_latex
from question_structuring.schema import load_jsonl, validate_record

STRUCTURED_ROOT = Path("/data/structured_datasets")
NIPS_DIR = STRUCTURED_ROOT / "nips_task34"
XES_DIR = STRUCTURED_ROOT / "xes3g5m"


def test_repair_baim_escapes_and_canonical_compare():
    assert repair_baim_escapes("$$\\frac{3}{8}\text{ m}^2$$") == "$$\\frac{3}{8}\\text{ m}^2$$"
    assert repair_baim_escapes("A circle with an arc.") == "A circle with an arc."
    assert repair_baim_escapes("$$2 \times 3$$") == "$$2 \\times 3$$"
    assert canonical_compare_str("1 3/4") == canonical_compare_str("$$1\\frac{3}{4}$$")
    assert canonical_compare_str("2 × (−2)") == canonical_compare_str("$$2 \\times (-2)$$")
    assert canonical_compare_str("7m") != canonical_compare_str("$$7nn$$")
    assert canonical_compare_str("−4/6") != canonical_compare_str("$$\\frac{4}{6}$$")


def test_unicode_math_to_latex():
    assert "\\begin{pmatrix}" in unicode_math_to_latex("(−3\n−9)")
    assert "\\frac{9}{13}" in unicode_math_to_latex("⁹⁄₁₃")
    assert "^{2}" in unicode_math_to_latex("12n²")


@pytest.mark.skipif(not (NIPS_DIR / "questions.jsonl").exists(), reason="NIPS34 structured dataset not built")
def test_nips34_structured_integrity():
    records = load_jsonl(NIPS_DIR / "questions.jsonl")
    manifest = json.load(open(NIPS_DIR / "manifest.json", encoding="utf-8"))
    keyid = json.load(open(ROOT / "data/nips_task34/keyid2idx.json", encoding="utf-8"))

    assert len(records) == 948
    assert manifest["n_questions"] == 948

    seen_qids = set()
    seen_pykt = set()
    by_qid = {}
    n_imgs_checked = 0

    for rec in records:
        errs = validate_record(rec, dataset_dir=NIPS_DIR)
        assert not errs, f"Schema errors for qid={rec['question_id']}: {errs}"
        qid = rec["question_id"]
        by_qid[qid] = rec
        seen_qids.add(int(qid))
        seen_pykt.add(rec["pykt_question_idx"])
        assert rec["pykt_question_idx"] == keyid["questions"][qid]
        assert rec["answer"]["correct_option"] in ("A", "B", "C", "D")
        assert len(rec["knowledge_components"]["pykt_kc_idxs"]) >= 1
        assert rec["metadata"]["qa_status"] in ("verified_consensus", "visually_adjudicated")

        for asset in rec["images"]:
            p = NIPS_DIR / asset["rel_path"]
            assert p.exists() and p.stat().st_size > 100
            im = cv2.imread(str(p))
            assert im is not None
            assert im.shape[1] == asset["width"] and im.shape[0] == asset["height"]
            assert asset["bbox_xyxy"] is not None and len(asset["bbox_xyxy"]) == 4
            n_imgs_checked += 1

    assert seen_qids == set(range(948))
    assert seen_pykt == set(range(948))
    assert n_imgs_checked == manifest["n_total_cropped_images"] == 549
    # Verify single-file questions.json matches questions.jsonl
    q_json = json.load(open(NIPS_DIR / "questions.json", encoding="utf-8"))
    assert len(q_json) == 948 and q_json["138"]["options"]["A"]["text"] == "7nn"

    # Spot-check visually adjudicated items
    assert by_qid["112"]["stem"]["text"] == "If each square on the grid is 1/5 cm by 1/5 cm, what is the area of the triangle?"
    assert by_qid["138"]["options"]["A"]["text"] == "7nn"
    assert by_qid["717"]["options"]["A"]["text"] == "8nn"
    assert by_qid["240"]["options"]["A"]["text"] == "−4/6"
    assert by_qid["418"]["options"]["A"]["text"] == "2 × 2 × 3 × 3 × 3 × 5"
    assert "\x1f" not in by_qid["205"]["stem"]["text"]
    assert by_qid["459"]["images"][0]["includes_option_markers"] is True
    assert by_qid["688"]["images"][0]["includes_option_markers"] is True
    assert len(by_qid["4"]["options"]["A"]["image_ids"]) == 1
    assert len(by_qid["277"]["options"]["D"]["image_ids"]) == 0
    assert "rotational symmetry" in by_qid["277"]["options"]["D"]["text"]
    assert len(by_qid["674"]["options"]["C"]["image_ids"]) == 1
    assert by_qid["43"]["answer"]["correct_option"] == "B"
    assert by_qid["860"]["answer"]["correct_option"] == "B"
    # Verify QA-remediated LaTeX & placeholder fixes
    assert by_qid["230"]["options"]["A"]["text_latex"] == "$>$"
    assert by_qid["760"]["options"]["A"]["text_latex"] == "$>$"
    assert by_qid["945"]["options"]["A"]["text_latex"] == "$>$"
    assert "[image:" not in by_qid["144"]["stem"]["text"].lower()
    assert by_qid["62"]["options"]["A"]["text"] == "A"
    assert "polygon" in by_qid["62"]["options"]["A"].get("image_description", "").lower()
    assert manifest["files"]["questions_json"] == "questions.json"


@pytest.mark.skipif(not (XES_DIR / "questions.jsonl").exists(), reason="XES3G5M structured dataset not built")
def test_xes3g5m_structured_integrity():
    records = load_jsonl(XES_DIR / "questions.jsonl")
    manifest = json.load(open(XES_DIR / "manifest.json", encoding="utf-8"))

    assert len(records) == 7652
    assert manifest["n_questions"] == 7652
    assert manifest["upstream_option_image_questions_repaired"] == 42
    assert manifest["n_unreferenced_official_images"] == 0

    seen_qids = set()
    by_qid = {}
    for rec in records:
        errs = validate_record(rec, dataset_dir=XES_DIR)
        assert not errs, f"Schema errors for XES qid={rec['question_id']}: {errs}"
        qid = rec["question_id"]
        by_qid[qid] = rec
        seen_qids.add(int(qid))
        assert rec["pykt_question_idx"] == int(qid)
        assert len(rec["knowledge_components"]["pykt_kc_idxs"]) >= 1
        assert "question_" not in rec["stem"]["text"]

    assert seen_qids == set(range(7652))
    q_json = json.load(open(XES_DIR / "questions.json", encoding="utf-8"))
    assert len(q_json) == 7652 and q_json["279"]["options"]["C"]["image_ids"] == ["question_279-image_2"]

    # Verify repaired option images on qid=279 and qid=355 (stem + 4 distinct option images)
    assert [by_qid["279"]["options"][k]["image_ids"][0] for k in "ABCD"] == [
        "question_279-image_0",
        "question_279-image_1",
        "question_279-image_2",
        "question_279-image_3",
    ]
    assert by_qid["355"]["stem"]["image_ids"] == ["question_355-image_0"]
    assert [by_qid["355"]["options"][k]["image_ids"][0] for k in "ABCD"] == [
        "question_355-image_1",
        "question_355-image_2",
        "question_355-image_3",
        "question_355-image_4",
    ]
    # Verify \cdots never mangled to '·s' and repaired analysis LaTeX delimiters
    assert "·s" not in by_qid["4352"]["options"]["A"]["text"]
    assert "…" in by_qid["4352"]["options"]["A"]["text"]
    assert by_qid["471"]["metadata"].get("upstream_analysis_latex_repaired") is True
    assert manifest["files"]["questions_json"] == "questions.json"
