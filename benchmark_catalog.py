"""Measure server-side catalog retrieval and view write-back on disposable data."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from application import BUNDLED_PAPERS, create_services
from catalog_store import ADD_VIEWS, CatalogStore, FIND
from config import ROOT, Settings
from web import create_app

LITERAL = """
SELECT file FROM paper_search
WHERE strpos(lower(title), lower(%(query)s)) > 0 OR strpos(lower(authors), lower(%(query)s)) > 0
   OR strpos(lower(arxiv_id), lower(%(query)s)) > 0 OR strpos(lower(file), lower(%(query)s)) > 0
ORDER BY file
"""
QUERIES = ("attention", "transfomers", "1706.03762", "residual learning",
           "sequence transduction", "нейронные сети", "zzznomatch")


@contextmanager
def sandbox(dsn, redis_url):
    """Use a unique PostgreSQL schema and Redis keys. Never clear a shared database."""
    name = "bench_" + uuid4().hex
    schema = sql.Identifier(name)
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            isolated = make_conninfo(dsn, options=f"-c search_path={name},public")
            store = CatalogStore(isolated, redis_url, prefix=f"sciencehelpy:{{{name}}}")
            try:
                store.initialize()
                yield store
            finally:
                store.close()
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def search_run(conn, statement, repeats):
    times, examples, blocks, reads = [], {}, 0, 0
    for term in QUERIES:
        args = {"query": term}
        examples[term] = [row[0] for row in conn.execute(statement, args).fetchmany(3)]
        plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statement, args).fetchone()[0][0]["Plan"]
        blocks += plan["Shared Hit Blocks"]
        reads += plan["Shared Read Blocks"]
    for _ in range(repeats):
        for term in QUERIES:
            start = perf_counter()
            conn.execute(statement, {"query": term}).fetchall()
            times.append(1000 * (perf_counter() - start))
    times.sort()
    return dict(queries=len(times), p50_ms=round(median(times), 3),
                p95_ms=round(times[(95 * len(times)-1)//100], 3),
                blocks_hit=blocks, blocks_read=reads, top3=examples)


def api_runs(settings, dsn, rounds):
    """Match the two user-visible search paths on the same bundled files."""
    for backend, connection in (("local", ""), ("postgres", dsn)):
        app = create_app(replace(settings, postgres_dsn=connection, redis_url="", views_redis_url=""))
        try:
            with app.test_client() as client:
                for run in range(rounds + 1):
                    times = []
                    for term in QUERIES * 10:
                        start = perf_counter()
                        response = client.get("/api/papers", query_string={"q": term})
                        times.append(1000 * (perf_counter() - start))
                        if response.status_code != 200 or response.headers["X-Catalog-Search"] != backend:
                            raise RuntimeError("Unexpected search backend")
                    if run:
                        times.sort()
                        print(json.dumps(dict(run=run, api=backend, rows=5, queries=len(times),
                                              p50_ms=round(median(times), 3),
                                              p95_ms=round(times[(95 * len(times)-1)//100], 3))))
        finally:
            if "catalog" in app.extensions:
                app.extensions["catalog"].close()


def view_run(store, buffered, count, run):
    key = f"test-{run}-{buffered}.pdf"
    start = perf_counter()
    if buffered:
        for _ in range(count):
            store.opened(key)
        updates = store.flush()
    else:
        with store.pool.connection() as conn:
            for _ in range(count):
                conn.execute(ADD_VIEWS, (key, 1))
        updates = count
    ms = 1000 * (perf_counter() - start)
    if store.totals().get(key) != count:
        raise RuntimeError("Incorrect view total")
    return dict(buffered=buffered, opens=count, total_ms=round(ms, 2), upserts=updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--opens", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    settings = Settings.from_env()
    if not settings.postgres_dsn or not settings.views_redis_url or min(vars(args).values()) <= 0:
        parser.error("Set SCIENCEHELPY_POSTGRES_DSN and SCIENCEHELPY_VIEWS_REDIS_URL, use positive counts")
    with TemporaryDirectory() as root, sandbox(settings.postgres_dsn, settings.views_redis_url) as store:
        pdfs = Path(root) / "pdfs"
        pdfs.mkdir()
        for i in range(1, 6):
            name = f"{i}.pdf"
            (pdfs / name).write_bytes((ROOT / "pdfs" / name).read_bytes())
            (pdfs / name).with_suffix(".meta.json").write_text(json.dumps(BUNDLED_PAPERS[name]))
        settings = replace(settings, pdf_dir=pdfs, events_db=Path(root) / "events.db")
        library, _, _ = create_services(settings)
        with store.pool.connection() as conn:
            start = perf_counter()
            result = store.sync(library, rebuild=True)
            print(json.dumps(dict(**result, rebuild_ms=round(1000*(perf_counter()-start), 2),
                                  pg=conn.info.server_version, redis=store.redis.info("server")["redis_version"])))
            api_runs(settings, store.pool.conninfo, args.rounds)
            conn.execute("""
                INSERT INTO paper_search(file, version, title, authors, arxiv_id, opening)
                VALUES ('ru.pdf','1','Архитектура нейронной сети','Иванов','','Классификация изображений')
            """)
            conn.execute("""
                INSERT INTO paper_search(file, version, title, authors, arxiv_id, opening)
                SELECT i || '-test.pdf', '1', 'A study of ocean currents ' || i, 'Author ' || (i %% 50), '',
                       'Ocean temperature and atmospheric variability ' || md5(i::text)
                FROM generate_series(1, %s) AS i
            """, (args.rows,))
            conn.execute("VACUUM ANALYZE paper_search")
            for run in range(args.rounds):
                variants = [("literal", LITERAL), ("indexed", FIND)]
                for mode, statement in (variants[::-1] if run % 2 else variants):
                    sample = search_run(conn, statement, 10)
                    print(json.dumps(dict(run=run+1, mode=mode, rows=args.rows+6, **sample), ensure_ascii=False))
                for buffered in (False, True) if run % 2 == 0 else (True, False):
                    print(json.dumps(dict(run=run+1, **view_run(store, buffered, args.opens, run))))


if __name__ == "__main__":
    main()
