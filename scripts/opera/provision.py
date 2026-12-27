"""Fetch only the locked files. Download in the external run directory."""

import json
from pathlib import Path

import requests

from prepare import digest


def fetch(root, repo, entry):
    dst = root / "models" / repo.split("/")[1] / entry["name"]
    dst.parent.mkdir(exist_ok=True, parents=True)
    part = dst.with_suffix(dst.suffix + ".part")
    if dst.exists():
        if digest(dst) != entry["sha256"]:
            raise ValueError(f"wrong weight hash: {dst}")
        return
    for url in [
        f"https://modelscope.cn/models/{repo}/resolve/master/",
        f"https://huggingface.co/{repo}/resolve/{entry['revision']}/",
    ]:
        offset = part.stat().st_size if part.exists() else 0
        try:
            if offset < entry["size"]:
                with requests.get(
                    url + dst.name,
                    headers={"Range": f"bytes={offset}-"} if offset else {},
                    stream=True,
                    timeout=90,
                ) as r:
                    r.raise_for_status()
                    if offset and r.status_code != 206:
                        continue
                    with part.open("ab") as fh:
                        for chunk in r.iter_content(1024**2):
                            fh.write(chunk)
            if part.stat().st_size == entry["size"] and digest(part) == entry["sha256"]:
                part.rename(dst)
                return
        except requests.RequestException as exc:
            print(type(exc).__name__)
    raise RuntimeError(f"unverified file {part}")


if __name__ == "__main__":
    for repo, entries in json.loads(
        Path(__file__).with_name("weights.json").read_text()
    ).items():
        for entry in entries:
            fetch(Path.cwd(), repo, entry)
