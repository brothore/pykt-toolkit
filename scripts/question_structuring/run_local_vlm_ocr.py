"""Local GPU/CPU OCR & VLM runner/benchmark for NIPS34 (Eedi) math slides.

Supports 4 open-source local engines (all runnable on NVIDIA A10 24GB GPU when idle,
and on multi-core CPU when GPU is occupied by training jobs):
  1. mineru25      : opendatalab/MinerU2.5-2509-1.2B (2.15 GB BF16, two-stage layout + content)
  2. qwen3vl2b     : Qwen/Qwen3-VL-2B-Instruct (3.96 GB BF16, direct structured MCQ JSON extraction)
  3. paddleocr_vl  : PaddlePaddle/PaddleOCR-VL (1.79 GB BF16, lightweight document VLM)
  4. pix2text_mfr  : breezedeus/pix2text-mfr-1.5 (110 MB, dedicated math formula-to-LaTeX OCR)

GPU Safety Policy:
  When --device auto is used, CUDA is selected ONLY if free VRAM >= 6 GiB (respecting active training jobs).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

DEFAULT_PILOT_QIDS = [0, 1, 2, 4, 10, 138, 240, 459]
RAW_IMG_DIR = Path("/data/raw_datasets/nips2020_eedi/extracted_task34/data/images")


def select_device(requested: str, min_free_gib: float = 6.0) -> str:
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gib = free_b / (1024**3)
        if requested == "cuda":
            if free_gib < min_free_gib:
                raise RuntimeError(
                    f"Refusing --device cuda: only {free_gib:.2f} GiB VRAM free (< {min_free_gib} GiB guard)."
                )
            return "cuda"
        if free_gib >= min_free_gib:
            return "cuda"
        print(f"[auto-device] GPU free VRAM={free_gib:.2f} GiB < {min_free_gib} GiB; falling back to CPU.")
    return "cpu"


def _load_qwen_processor(proc_cls, img_proc_cls, repo: str, cache_dir: str):
    """Load Qwen2VL / Qwen3VL processor cleanly even when torchvision is not installed (images-only)."""
    from transformers import AutoTokenizer
    from transformers.video_processing_utils import BaseVideoProcessor

    ip = img_proc_cls.from_pretrained(repo, cache_dir=cache_dir)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)
    vp = BaseVideoProcessor.__new__(BaseVideoProcessor)
    # Bypass video_processor type check if needed by setting attributes directly when BaseVideoProcessor is stubbed
    proc = proc_cls.__new__(proc_cls)
    proc.image_processor = ip
    proc.tokenizer = tok
    proc.video_processor = vp
    proc.chat_template = getattr(tok, "chat_template", None)
    proc.image_token = "<|image_pad|>" if not hasattr(tok, "image_token") else tok.image_token
    proc.video_token = "<|video_pad|>" if not hasattr(tok, "video_token") else tok.video_token
    proc.image_token_id = getattr(tok, "image_token_id", tok.convert_tokens_to_ids(proc.image_token))
    proc.video_token_id = getattr(tok, "video_token_id", tok.convert_tokens_to_ids(proc.video_token))
    proc.audio_tokenizer = None
    return proc


def run_mineru25(qids: List[int], img_dir: Path, device: str, cache_dir: str, num_threads: int) -> Dict[str, Any]:
    from mineru_vl_utils import MinerUClient
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor, Qwen2VLProcessor

    if device == "cpu":
        torch.set_num_threads(num_threads)

    repo = "opendatalab/MinerU2.5-2509-1.2B"
    t_load0 = time.perf_counter()
    dtype = torch.bfloat16
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        repo,
        dtype=dtype,
        cache_dir=cache_dir,
    ).to(device).eval()
    processor = _load_qwen_processor(Qwen2VLProcessor, Qwen2VLImageProcessor, repo, cache_dir)
    client = MinerUClient(
        backend="transformers",
        model=model,
        processor=processor,
    )
    load_s = round(time.perf_counter() - t_load0, 2)

    items: Dict[str, Any] = {}
    for qid in qids:
        im = Image.open(img_dir / f"{qid}.jpg").convert("RGB")
        t0 = time.perf_counter()
        blocks = client.two_step_extract(im)
        dt = round(time.perf_counter() - t0, 2)
        block_list = getattr(blocks, "blocks", blocks)
        parsed_blocks = []
        for blk in block_list:
            if isinstance(blk, dict):
                parsed_blocks.append(dict(blk))
            elif hasattr(blk, "model_dump"):
                parsed_blocks.append(blk.model_dump())
            elif hasattr(blk, "__dict__"):
                parsed_blocks.append(dict(blk.__dict__))
            else:
                parsed_blocks.append(blk)
        items[str(qid)] = {"elapsed_s": dt, "n_blocks": len(parsed_blocks), "blocks": parsed_blocks}
        print(f"[mineru25] qid={qid:3d} ({dt:5.2f}s, blocks={len(parsed_blocks)})", flush=True)

    return {
        "engine": "mineru25",
        "repo": repo,
        "device": device,
        "dtype": str(dtype),
        "load_seconds": load_s,
        "items": items,
    }


def run_qwen3vl2b(qids: List[int], img_dir: Path, device: str, cache_dir: str, num_threads: int) -> Dict[str, Any]:
    from transformers import Qwen2VLImageProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    if device == "cpu":
        torch.set_num_threads(num_threads)

    repo = "Qwen/Qwen3-VL-2B-Instruct"
    t_load0 = time.perf_counter()
    dtype = torch.bfloat16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        repo,
        dtype=dtype,
        cache_dir=cache_dir,
    ).to(device).eval()
    processor = _load_qwen_processor(Qwen3VLProcessor, Qwen2VLImageProcessor, repo, cache_dir)
    load_s = round(time.perf_counter() - t_load0, 2)

    prompt = (
        "Transcribe this multiple-choice math question slide verbatim into strict JSON with keys:\n"
        '{"stem_latex": str, "options": {"A": str, "B": str, "C": str, "D": str}, '
        '"has_stem_figure": bool, "has_option_images": bool}.\n'
        "Rules: Use LaTeX ($...$) for fractions, exponents, roots, and math symbols. "
        "Do NOT solve the question. Do NOT paraphrase or describe diagrams inside stem_latex. "
        "If an option is purely a diagram/picture, write \"[IMAGE]\" for that option. Return JSON only."
    )

    items: Dict[str, Any] = {}
    for qid in qids:
        im = Image.open(img_dir / f"{qid}.jpg").convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=384, do_sample=False)
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_txt = processor.decode(gen_ids, skip_special_tokens=True).strip()
        dt = round(time.perf_counter() - t0, 2)
        parsed = None
        m = re.search(r"\{.*\}", raw_txt, flags=re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
        items[str(qid)] = {"elapsed_s": dt, "raw_output": raw_txt, "parsed_json": parsed}
        print(f"[qwen3vl2b] qid={qid:3d} ({dt:5.2f}s, json_ok={parsed is not None})", flush=True)

    return {
        "engine": "qwen3vl2b",
        "repo": repo,
        "device": device,
        "dtype": str(dtype),
        "load_seconds": load_s,
        "items": items,
    }


def _ensure_torchvision_pil_shim() -> None:
    """Provide a minimal PIL-backed torchvision.transforms.functional shim when torchvision is absent."""
    import importlib.machinery
    import importlib.util
    import sys
    import types
    from PIL import ImageOps

    if importlib.util.find_spec("torchvision") is not None:
        return

    def _pad(img: Image.Image, padding, fill=0, padding_mode="constant") -> Image.Image:
        if isinstance(padding, int):
            border = (padding, padding, padding, padding)
        elif len(padding) == 2:
            border = (padding[0], padding[1], padding[0], padding[1])
        else:
            border = tuple(padding)
        return ImageOps.expand(img, border=border, fill=fill)

    def _center_crop(img: Image.Image, output_size) -> Image.Image:
        if isinstance(output_size, int):
            th, tw = output_size, output_size
        else:
            th, tw = int(output_size[0]), int(output_size[1])
        w, h = img.size
        left = int(round((w - tw) / 2.0))
        top = int(round((h - th) / 2.0))
        return img.crop((left, top, left + tw, top + th))

    tv = types.ModuleType("torchvision")
    tv.__spec__ = importlib.machinery.ModuleSpec("torchvision", None)
    tv_t = types.ModuleType("torchvision.transforms")
    tv_t.__spec__ = importlib.machinery.ModuleSpec("torchvision.transforms", None)
    tv_f = types.ModuleType("torchvision.transforms.functional")
    tv_f.__spec__ = importlib.machinery.ModuleSpec("torchvision.transforms.functional", None)
    tv_f.pad = _pad
    tv_f.center_crop = _center_crop
    tv_t.functional = tv_f
    tv.transforms = tv_t
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.transforms"] = tv_t
    sys.modules["torchvision.transforms.functional"] = tv_f


def run_paddleocr_vl(qids: List[int], img_dir: Path, device: str, cache_dir: str, num_threads: int) -> Dict[str, Any]:
    _ensure_torchvision_pil_shim()
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, AutoModelForCausalLM, PreTrainedTokenizerFast
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    if device == "cpu":
        torch.set_num_threads(num_threads)

    repo = "PaddlePaddle/PaddleOCR-VL"
    t_load0 = time.perf_counter()
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        trust_remote_code=True,
        dtype=dtype,
        cache_dir=cache_dir,
    ).to(device).eval()
    img_proc = AutoImageProcessor.from_pretrained(repo, trust_remote_code=True, cache_dir=cache_dir)
    tok = PreTrainedTokenizerFast.from_pretrained(repo, cache_dir=cache_dir)
    chat_tpl_path = hf_hub_download(repo, "chat_template.jinja", cache_dir=cache_dir)
    chat_tpl = Path(chat_tpl_path).read_text(encoding="utf-8")
    proc_cls = get_class_from_dynamic_module(
        "processing_paddleocr_vl.PaddleOCRVLProcessor", repo, cache_dir=cache_dir
    )
    processor = proc_cls(image_processor=img_proc, tokenizer=tok, chat_template=chat_tpl)
    load_s = round(time.perf_counter() - t_load0, 2)

    items: Dict[str, Any] = {}
    for qid in qids:
        im = Image.open(img_dir / f"{qid}.jpg").convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ]
        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                repetition_penalty=1.12,
                no_repeat_ngram_size=8,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_txt = processor.decode(gen_ids, skip_special_tokens=True).strip()
        dt = round(time.perf_counter() - t0, 2)
        items[str(qid)] = {"elapsed_s": dt, "raw_output": raw_txt}
        print(f"[paddleocr_vl] qid={qid:3d} ({dt:5.2f}s, len={len(raw_txt)})", flush=True)

    return {
        "engine": "paddleocr_vl",
        "repo": repo,
        "device": device,
        "dtype": str(dtype),
        "load_seconds": load_s,
        "items": items,
    }


def run_pix2text_mfr(qids: List[int], img_dir: Path, device: str, cache_dir: str, num_threads: int) -> Dict[str, Any]:
    """Benchmark dedicated 114MB math formula OCR (breezedeus/pix2text-mfr-1.5 ONNX) on cropped option/formula patches."""
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, AutoTokenizer

    repo = "breezedeus/pix2text-mfr-1.5"
    t_load0 = time.perf_counter()
    enc_p = hf_hub_download(repo, "encoder_model.onnx", cache_dir=cache_dir)
    dec_p = hf_hub_download(repo, "decoder_model.onnx", cache_dir=cache_dir)
    cfg_p = hf_hub_download(repo, "config.json", cache_dir=cache_dir)
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    img_proc = AutoImageProcessor.from_pretrained(repo, cache_dir=cache_dir)
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    enc_sess = ort.InferenceSession(enc_p, sess_options=sess_opts, providers=providers)
    dec_sess = ort.InferenceSession(dec_p, sess_options=sess_opts, providers=providers)
    load_s = round(time.perf_counter() - t_load0, 2)

    bos_id = int(cfg.get("decoder_start_token_id", tok.bos_token_id or 1))
    eos_id = int(cfg.get("eos_token_id", tok.eos_token_id or 2))

    def _infer_formula(patch: Image.Image, max_len: int = 96) -> str:
        pv = img_proc(images=patch, return_tensors="np")["pixel_values"].astype(np.float32)
        enc_in_name = enc_sess.get_inputs()[0].name
        enc_out = enc_sess.run(None, {enc_in_name: pv})[0]
        seq = [bos_id]
        dec_in_names = [i.name for i in dec_sess.get_inputs()]
        for _ in range(max_len):
            feed = {}
            for name in dec_in_names:
                if "input_ids" in name:
                    feed[name] = np.array([seq], dtype=np.int64)
                elif "encoder_hidden" in name:
                    feed[name] = enc_out
                elif "attention_mask" in name:
                    feed[name] = np.ones((1, len(seq)), dtype=np.int64)
            logits = dec_sess.run(None, feed)[0]
            next_id = int(np.argmax(logits[0, -1]))
            if next_id == eos_id:
                break
            seq.append(next_id)
        return tok.decode(seq[1:], skip_special_tokens=True).strip()

    layout = json.load(open("/data/structured_datasets/nips_task34/cache/layout_v2.json", encoding="utf-8"))
    items: Dict[str, Any] = {}
    for qid in qids:
        im = Image.open(img_dir / f"{qid}.jpg").convert("RGB")
        W, H = im.size
        lay = layout[str(qid)]
        patches = {}
        if lay["layout_type"] == "row_4":
            ordered = sorted("ABCD", key=lambda k: lay["circles"][k]["cx"])
            cxs = {k: lay["circles"][k]["cx"] for k in "ABCD"}
            cy2 = max(lay["circles"][k]["bbox_xyxy"][3] for k in "ABCD")
            for idx, k in enumerate(ordered):
                xl = 8 if idx == 0 else int((cxs[ordered[idx - 1]] + cxs[k]) / 2)
                xr = W - 8 if idx == 3 else int((cxs[k] + cxs[ordered[idx + 1]]) / 2)
                patches[f"opt_{k}"] = im.crop((xl, cy2 + 4, xr, lay["y_bot"] - 4))
        elif lay["layout_type"] == "grid_2x2" and qid == 2:
            # Test qid=2 (4 arithmetic expressions right of A/B/C/D circles!)
            for k in "ABCD":
                cx1, cy1, cx2, cy2 = lay["circles"][k]["bbox_xyxy"]
                xl = cx2 + 4
                xr = (lay["circles"]["B"]["bbox_xyxy"][0] - 8) if k in ("A", "C") else (W - 8)
                patches[f"opt_{k}"] = im.crop((xl, max(lay["y_top"], cy1 - 8), xr, min(lay["y_bot"], cy2 + 8)))
        else:
            patches["stem_top"] = im.crop((0, lay["y_top"], W, int(H * 0.45)))

        t0 = time.perf_counter()
        preds = {name: _infer_formula(patch) for name, patch in patches.items()}
        dt = round(time.perf_counter() - t0, 2)
        items[str(qid)] = {"elapsed_s": dt, "predictions": preds}
        print(f"[pix2text_mfr] qid={qid:3d} ({dt:5.2f}s): {preds}", flush=True)

    return {
        "engine": "pix2text_mfr",
        "repo": repo,
        "device": device,
        "dtype": "onnx_fp32",
        "load_seconds": load_s,
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=["mineru25", "qwen3vl2b", "paddleocr_vl", "pix2text_mfr"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--qids", default=",".join(str(q) for q in DEFAULT_PILOT_QIDS))
    parser.add_argument("--img-dir", default=str(RAW_IMG_DIR))
    parser.add_argument("--cache-dir", default="/dev/shm/ocr_bench_cache")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    qids = [int(x) for x in args.qids.split(",") if x.strip()]
    device = select_device(args.device)
    print(f"Running engine={args.engine} on device={device} (qids={qids})", flush=True)

    runners = {
        "mineru25": run_mineru25,
        "qwen3vl2b": run_qwen3vl2b,
        "paddleocr_vl": run_paddleocr_vl,
        "pix2text_mfr": run_pix2text_mfr,
    }
    res = runners[args.engine](qids, Path(args.img_dir), device, args.cache_dir, args.threads)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Saved benchmark results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
