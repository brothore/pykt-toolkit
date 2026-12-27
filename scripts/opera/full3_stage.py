"""Verify each semantic branch before encoding, train fold 0, compare validation windows."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from audit_pilot import warnings_for
from compare import compare
from explain import validate
from flash_trial import read, write

F = Path("/data/opera-review/full3")
R = F.parent
DATA = Path("/data/pykt_datasets/data/jiuzhang_grade3")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalize_scored(bank, q):
    """Only drop unscored names. Never infer scores, answers or new concepts."""
    for j in range(3):
        d = bank / "attempts" / str(q["id"]) / str(j)
        result = read(d / "result.json")
        if (
            result.get("error") != "KC mismatch"
            or result.get("provider") != "PrimaLabs"
        ):
            continue
        y = read(d / "parsed.json")
        expected = read(d / "request.json")["response_format"]["json_schema"]["schema"][
            "properties"
        ]["jy_question_id"]["const"]
        if y["jy_question_id"] != expected:
            raise ValueError("alias mismatch")
        if not all(
            set(v["mastery_level"]) <= set(v["involved_kcs"])
            for v in y["analysis"].values()
        ):
            continue
        for v in y["analysis"].values():
            v["involved_kcs"] = [
                k for k in v["involved_kcs"] if k in v["mastery_level"]
            ]
        y["jy_question_id"] = q["qid"]
        try:
            validate(q, y)
        except ValueError:
            continue
        return dict(output=y, source=str(d), edit="drop unscored names")
    return None


def stage(branch):
    folder = F / branch
    if branch == "flash":
        report = read(folder / "finished.json")
        excluded = set(read(folder / "plan.json")["skipped"])
    else:
        report = read(folder / "bank/progress.json")
        if report["processed"] != 9292:
            raise ValueError("incomplete Qwen")
        excluded = set()
    bank = folder / "bank"
    dest = folder / "validated"
    dest.mkdir(exist_ok=True)
    for name in ["items.json", "map.json"]:
        if digest(bank / name) != digest(R / "v4/items/3" / name):
            raise ValueError("source bank changed")
    raw = read(bank / "items.json")
    lineage = {}
    flags = {}
    missing = {}
    repairs = {}
    link = dest / "explanations"
    link.mkdir(exist_ok=True)
    if link.is_symlink():
        raise ValueError("unexpected symlink")
    for i, q in enumerate(raw):
        src = bank / "explanations" / f"{i}.json"
        dst = link / src.name
        if not src.exists() and branch == "flash" and i not in excluded:
            corrected = normalize_scored(bank, q)
            if corrected:
                repairs[i] = corrected["source"]
                write(dst, corrected)
                src = dst
        if not src.exists():
            if i in excluded:
                reason = "privacy guard"
            elif branch == "flash" and all(
                (bank / "attempts" / str(i) / str(j) / "result.json").exists()
                and not read(bank / "attempts" / str(i) / str(j) / "result.json")[
                    "valid"
                ]
                for j in range(3)
            ):
                reason = "three failed attempts"
            elif branch == "qwen" and all(
                (bank / "explanations" / f"{i}.fail{j}").exists() for j in range(3)
            ):
                reason = "three failed attempts"
            else:
                raise FileNotFoundError(src)
            q["invalid"] = reason
            missing[i] = reason
            continue
        if src != dst:
            if not dst.exists():
                dst.symlink_to(src)
            if dst.resolve() != src.resolve():
                raise ValueError(dst)
        rec = read(src)
        y = rec["output"]
        validate(q, y)
        if branch == "flash" and i not in repairs:
            source = Path(rec["source"])
            parsed = read(source / "parsed.json")
            result = read(source / "result.json")
            if (
                not result["valid"]
                or result["provider"] != "PrimaLabs"
                or dict(parsed, jy_question_id=q["qid"]) != y
            ):
                raise ValueError(src)
        issues = warnings_for(y)
        if len(y["correct_answer_explanation"]) > 240:
            issues.append("long solution")
        if issues:
            flags[i] = issues
        lineage[i] = digest(src)
    if len(lineage) - len(repairs) != report["valid"] or len(lineage) / len(raw) < 0.99:
        raise ValueError("coverage mismatch")
    write(
        dest / "audit.json",
        dict(
            coverage=len(lineage) / len(raw),
            raw_valid=report["valid"],
            repairs=repairs,
            missing=missing,
            flags=flags,
            hashes=lineage,
        ),
    )
    write(dest / "items.json", raw)
    shutil.copy2(bank / "map.json", dest / "map.json")
    print(
        branch,
        "valid",
        len(lineage),
        "missing",
        len(missing),
        "flags",
        len(flags),
        flush=True,
    )
    return dest


def call(script, *args, cpu=False):
    cmd = [sys.executable, "-u", script, *map(str, args)]
    print(cmd, flush=True)
    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(cmd, check=True, env=env)


def run(branch):
    dest = stage(branch)
    emb = F / branch / "vectors"
    if not (emb / "manifest.json").exists():
        call(
            "encode.py",
            dest,
            R / "models/bge-large-zh-v1.5",
            emb,
            "--mode",
            "full",
            "--qa",
            "exploratory-unreviewed",
        )
    for name in [branch, "flash-frozen"] if branch == "flash" else [branch]:
        d = F / "runs" / name
        if not (d / "all_results.json").exists():
            call(
                "train.py",
                DATA,
                dest,
                d,
                "--mode",
                "full",
                "--device",
                "cuda",
                "--semantic",
                emb,
                *(["--freeze"] if name.endswith("frozen") else []),
            )
        val = d / "validation_window"
        if not (val / "all_results.json").exists():
            call("windows.py", d, cpu=True)
        for baseline, path in [
            ("id", R / "runs/dev-id"),
            ("text", R / "v4/runs/text"),
            ("frozen", R / "v4/runs/frozen"),
            ("flash", F / "runs/flash"),
            ("qwen", F / "runs/qwen"),
        ]:
            ref = path / "validation_window"
            if ref != val and (ref / "all_results.json").exists():
                write(val / f"vs-{baseline}.json", compare(ref, val))


if __name__ == "__main__":
    run(sys.argv[1])
