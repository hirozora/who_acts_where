"""Fetch the selected official 2015/16 fixture payloads; each cache directory is version-specific."""
import argparse
import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


REV = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
BASE = f"https://raw.githubusercontent.com/statsbomb/open-data/{REV}/data"
LEAGUES = {"eng": (2, 380), "fra": (7, 377)}
LOCAL = threading.local()


def fetch(api_path, dest):
    if dest.exists():
        return
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        LOCAL.http.headers.update({"User-Agent": "football-research-onball/1.0"})
    for i in range(4):
        try:
            res = LOCAL.http.get(f"{BASE}/{api_path}.json", timeout=(15, 90))
            res.raise_for_status()
            content = res.content
            assert content.lstrip().startswith(b"[") and content.rstrip().endswith(b"]"), api_path
            part = dest.with_suffix(".part")
            with gzip.open(part, "wb", compresslevel=1) as out:
                out.write(content)
            part.replace(dest)
            return
        except requests.RequestException as error:
            if i == 3:
                raise
            print(f"Retry {api_path}: {error}", flush=True)
            time.sleep(2 ** i)


def main(cache, workers):
    tasks = []
    for name, (cid, count) in LEAGUES.items():
        root = cache / REV / name
        for sub in ("lineups", "events"):
            (root/sub).mkdir(parents=True, exist_ok=True)
        fetch(f"matches/{cid}/27", root/"fixtures.json.gz")
        with gzip.open(root/"fixtures.json.gz", "rt") as fh:
            fixtures = sorted(json.load(fh), key=lambda v: (v["match_date"], v["match_id"]))
        assert len(fixtures) == len({r["match_id"] for r in fixtures}) == count
        for m in fixtures:
            for sub in ("lineups", "events"):
                mid = m["match_id"]
                tasks.append((f"{sub}/{mid}", root/sub/f"{mid}.json.gz"))
    print(f"Fetching {len(tasks)} fixture files at {REV} using {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fetch, src, dest) for src, dest in tasks]
        for i, future in enumerate(as_completed(jobs), 1):
            future.result()
            if i % 50 == 0 or i == len(jobs):
                print(f"Downloaded or reused {i}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    main(args.cache, args.workers)
