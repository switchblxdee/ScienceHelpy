"""Compare the existing in-process cache with optional Redis on the PDF preview route."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from redis import Redis

from config import Settings
from library import render_pdf_page
from web import create_app


def measure(app, pages, clients, rounds):
    def requests(worker):
        timings, statuses = [], Counter()
        with app.test_client() as client:
            for index in range(len(pages) * rounds):
                page = pages[(index + worker * 11) % len(pages)]
                start = perf_counter()
                response = client.get(f"/papers/5.pdf/page/{page}.png")
                timings.append((perf_counter() - start) * 1000)
                cache_status = response.headers.get("X-Preview-Cache", "NONE")
                statuses[cache_status if response.status_code == 200 and response.data else "HTTP_ERROR"] += 1
        return timings, statuses

    timings, statuses = [], Counter()
    start = perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        for sample, counts in pool.map(requests, range(clients)):
            timings.extend(sample)
            statuses.update(counts)
    elapsed = perf_counter() - start
    timings.sort()
    info = render_pdf_page.cache_info()
    return dict(requests=len(timings), rps=round(len(timings) / elapsed, 1),
                p50_ms=round(median(timings), 2),
                p95_ms=round(timings[(95 * len(timings) - 1) // 100], 2),
                p99_ms=round(timings[(99 * len(timings) - 1) // 100], 2),
                renders=info.misses, responses=dict(statuses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis", required=True, help="URL of an isolated Redis used for benchmarking")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.clients <= 20 or not 1 <= args.rounds <= 20:
        parser.error("clients and rounds must be in [1, 20]")
    print("Redis", Redis.from_url(args.redis, socket_timeout=2).info("server")["redis_version"], flush=True)
    with TemporaryDirectory() as root:
        settings = replace(Settings.from_env(), events_db=Path(root) / "benchmark.sqlite3")
        # Give each benchmark run its own cache keys without clearing someone else's Redis.
        pdfs = Path(root) / "pdfs"
        pdfs.mkdir()
        (pdfs / "5.pdf").write_bytes((settings.pdf_dir / "5.pdf").read_bytes())
        settings = replace(settings, pdf_dir=pdfs)
        for size in (12, 64):
            pages = list(range(1, size + 1))
            for variant, url in (("local", ""), ("redis", args.redis)):
                render_pdf_page.cache_clear()
                app = create_app(replace(settings, redis_url=url))
                # Warm the same working set through HTTP before measuring steady-state behavior.
                measure(app, pages, 1, 1)
                before = render_pdf_page.cache_info().misses
                result = measure(app, pages, args.clients, args.rounds)
                result["renders"] -= before
                print(json.dumps({"pages": size, "cache": variant, **result}), flush=True)
                if result["responses"].get("HTTP_ERROR") or result["responses"].get("ERROR"):
                    raise SystemExit("Benchmark encountered request/cache errors")


if __name__ == "__main__":
    main()
