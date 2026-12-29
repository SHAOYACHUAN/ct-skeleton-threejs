"""Parallel HTTP range download (used for the TotalSegmentator weight archive)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
import urllib.request
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(args.url, method="HEAD", headers={"User-Agent": "ct-download/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers["Content-Length"])
    print(f"total {total / 1048576:.1f} MB", flush=True)

    chunk = args.chunk_mb * 1024 * 1024
    ranges = [(start, min(start + chunk - 1, total - 1)) for start in range(0, total, chunk)]
    tmp = out.with_suffix(out.suffix + ".part")
    with open(tmp, "wb") as f:
        f.truncate(total)

    def get_range(rng):
        for attempt in range(6):
            try:
                r_start, r_end = rng
                h = urllib.request.Request(
                    args.url,
                    headers={"User-Agent": "ct-download/1.0", "Range": f"bytes={r_start}-{r_end}"},
                )
                with urllib.request.urlopen(h, timeout=120) as r:
                    data = r.read()
                if len(data) != r_end - r_start + 1:
                    raise IOError(f"short read {len(data)} != {r_end - r_start + 1}")
                return r_start, data
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for r_start, data in ex.map(get_range, ranges):
            with open(tmp, "r+b") as f:
                f.seek(r_start)
                f.write(data)
            done += len(data)
            if done % (32 * 1024 * 1024) < chunk or done == total:
                el = time.time() - t0
                print(f"  {done / 1048576:.0f}/{total / 1048576:.0f} MB, {done / 1024 / max(el, 1e-6):.0f} KB/s", flush=True)

    tmp.replace(out)
    print(f"done {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
