"""Generate grade 3 with the unchanged pilot server and prompt."""

import concurrent.futures
import sys
import time
from pathlib import Path
from explain import generate, save
from flash_trial import read


def main():
    bank = Path(sys.argv[1])
    items = read(bank / "items.json")
    assert len(items) == 9292 and all(i == q["id"] for i, q in enumerate(items))
    folder = bank / "explanations"
    jobs = [(folder, dict(q, language="zh")) for q in items]
    start = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for n, ok in enumerate(pool.map(generate, jobs), 1):
            done += int(ok)
            if n % 20 == 0 or n == len(jobs):
                save(
                    bank / "progress.json",
                    dict(
                        start=start,
                        utc=time.time(),
                        processed=n,
                        valid=done,
                        total=len(jobs),
                    ),
                )
    if done < len(items) * 0.99:
        raise ValueError("coverage below 99%")


if __name__ == "__main__":
    main()
