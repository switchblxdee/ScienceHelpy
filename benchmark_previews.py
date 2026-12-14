"""Replay the same skewed, read-only PDF workload against LRU and LRU + Redis."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from redis import Redis

from config import Settings
from library import render_pdf_page
from web import create_app


def measure(app, streams, redis):
    def requests(pages):
        timings, statuses = [], Counter()
        with app.test_client() as client:
            for page in pages:
                start = perf_counter()
                response = client.get(f"/papers/5.pdf/page/{page}.png")
                timings.append((perf_counter() - start) * 1000)
                cache_status = response.headers.get("X-Preview-Cache", "NONE")
                statuses[cache_status if response.status_code == 200 and response.data else "HTTP_ERROR"] += 1
        return timings, statuses

    timings, statuses = [], Counter()
    before = render_pdf_page.cache_info().misses
    metrics = redis.info("stats")
    start = perf_counter()
    with ThreadPoolExecutor(len(streams)) as pool:
        for sample, counts in pool.map(requests, streams):
            timings.extend(sample)
            statuses.update(counts)
    elapsed = perf_counter() - start
    stats = redis.info("stats")
    timings.sort()
    return dict(requests=len(timings), rps=round(len(timings) / elapsed, 1),
                p50_ms=round(median(timings), 2),
                p95_ms=round(timings[(95 * len(timings) - 1) // 100], 2),
                p99_ms=round(timings[(99 * len(timings) - 1) // 100], 2),
                renders=render_pdf_page.cache_info().misses - before, responses=dict(statuses),
                **{k: stats[k] - metrics[k] for k in ("keyspace_hits", "keyspace_misses", "evicted_keys")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis", required=True, help="URL of an isolated Redis used for benchmarking")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--rounds", type=int, default=3, help="independent runs")
    parser.add_argument("--requests", type=int, default=256, help="warm requests per run, total")
    args = parser.parse_args()
    if not all(1 <= n <= 20 for n in [*args.clients, args.rounds]) or args.requests < max(args.clients):
        parser.error("clients and rounds must be in [1, 20], requests >= clients")
    redis = Redis.from_url(args.redis, socket_timeout=2)
    print(json.dumps({"redis": redis.info("server")["redis_version"]}), flush=True)
    with TemporaryDirectory() as root:
        settings = replace(Settings.from_env(), events_db=Path(root) / "benchmark.sqlite3", postgres_dsn="")
        pages = list(range(1, 65))
        for clients in args.clients:
            for run in range(args.rounds):
                # New path isolates cold runs. No FLUSHDB or eviction of unrelated namespaces by command.
                pdfs = Path(root) / f"{clients}-{run}"
                pdfs.mkdir()
                (pdfs / "5.pdf").write_bytes((settings.pdf_dir / "5.pdf").read_bytes())
                rng = Random(42 + run)
                trace = rng.choices(pages, weights=[1/i for i in pages], k=args.requests)
                variants = [("local", ""), ("redis", args.redis)]
                if run % 2:
                    variants.reverse()
                for variant, url in variants:
                    render_pdf_page.cache_clear()
                    app = create_app(replace(settings, pdf_dir=pdfs, redis_url=url))
                    for phase, sequence in (("cold", pages), ("warm", trace)):
                        streams = [sequence[i::clients] for i in range(clients)]
                        result = measure(app, streams, redis)
                        print(json.dumps(dict(clients=clients, run=run+1, phase=phase, cache=variant,
                                              **result)), flush=True)
                        if result["responses"].keys() & {"HTTP_ERROR", "ERROR", "NONE"}:
                            raise SystemExit("Benchmark encountered request/cache errors")


if __name__ == "__main__":
    main()
