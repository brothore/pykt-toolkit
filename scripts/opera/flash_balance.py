"""Save a private balance snapshot without sending any prompts."""

import time

import requests

from flash_trial import ROOT, get_key, write

if __name__ == "__main__":
    url = "https://api.deepseek.com/user/balance"
    r = requests.get(
        url,
        headers={"Authorization": "Bearer " + get_key()},
        timeout=20,
        allow_redirects=False,
    )
    r.raise_for_status()
    dest = ROOT / "private_balance"
    dest.mkdir(mode=0o700, exist_ok=True)
    write(
        dest / f"{time.time_ns()}.json",
        dict(url=url, date=r.headers.get("Date"), response=r.json()),
    )
    for x in r.json()["balance_infos"]:
        print(x["currency"], x["total_balance"])
