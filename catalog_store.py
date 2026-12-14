"""Rebuildable PostgreSQL catalog and durable totals for assistant opens."""

import argparse
from hashlib import sha256
import json
import logging
from time import perf_counter, sleep
from uuid import uuid4

import psycopg
from psycopg_pool import ConnectionPool
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from application import create_services
from config import Settings
from library import Library

log = logging.getLogger(__name__)
STORE_ERRORS = (psycopg.Error, RedisError)

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE TABLE IF NOT EXISTS paper_search (
    file text PRIMARY KEY, version text NOT NULL,
    title text NOT NULL, authors text NOT NULL, arxiv_id text NOT NULL,
    opening text NOT NULL,
    label text GENERATED ALWAYS AS (lower(title || ' ' || authors)) STORED,
    en tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A') ||
        setweight(to_tsvector('english', authors), 'B') ||
        setweight(to_tsvector('english', opening), 'C')) STORED,
    ru tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('russian', title), 'A') ||
        setweight(to_tsvector('russian', authors), 'B') ||
        setweight(to_tsvector('russian', opening), 'C')) STORED
);
CREATE INDEX IF NOT EXISTS paper_search_arxiv ON paper_search(arxiv_id);
CREATE INDEX IF NOT EXISTS paper_search_en ON paper_search USING gin(en);
CREATE INDEX IF NOT EXISTS paper_search_ru ON paper_search USING gin(ru);
CREATE INDEX IF NOT EXISTS paper_search_trgm ON paper_search USING gin(label gin_trgm_ops);
CREATE TABLE IF NOT EXISTS paper_views (file text PRIMARY KEY, views bigint NOT NULL);
CREATE TABLE IF NOT EXISTS view_batches (id uuid PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now());
"""

UPSERT = """
INSERT INTO paper_search(file, version, title, authors, arxiv_id, opening)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (file) DO UPDATE SET version=excluded.version, title=excluded.title,
    authors=excluded.authors, arxiv_id=excluded.arxiv_id, opening=excluded.opening
"""

FIND = """
WITH q AS (SELECT lower(%(query)s) AS term, websearch_to_tsquery('english', %(query)s) AS en,
                  websearch_to_tsquery('russian', %(query)s) AS ru)
SELECT p.file FROM paper_search p CROSS JOIN q
WHERE p.en @@ q.en OR p.ru @@ q.ru OR q.term <%% p.label
   OR p.arxiv_id = q.term OR p.file = q.term
ORDER BY (p.arxiv_id = q.term OR p.file = q.term OR lower(p.title) = q.term) DESC,
         greatest(ts_rank_cd(p.en, q.en), ts_rank_cd(p.ru, q.ru))
         + word_similarity(q.term, p.label) DESC, p.file
"""

ADD_VIEWS = """
INSERT INTO paper_views(file, views) VALUES (%s, %s)
ON CONFLICT (file) DO UPDATE SET views=paper_views.views + excluded.views
"""

# Store the id in the same hash as its immutable increments. A second consumer
# must finish the old batch before it can rotate another one.
ROTATE = """
if redis.call('EXISTS', KEYS[2]) == 0 then
    if redis.call('EXISTS', KEYS[1]) == 0 then return {} end
    redis.call('RENAME', KEYS[1], KEYS[2])
    redis.call('HSET', KEYS[2], '_batch', ARGV[1])
end
return redis.call('HGETALL', KEYS[2])
"""
ACK = """
if redis.call('HGET', KEYS[1], '_batch') == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class CatalogStore:
    def __init__(self, dsn: str, redis_url: str = "", *, prefix="sciencehelpy:{views}:v1"):
        self.pool = ConnectionPool(dsn, open=True, min_size=0, max_size=4, timeout=1.5,
                                   kwargs={"connect_timeout": 2, "autocommit": True})
        self.redis = Redis.from_url(redis_url, decode_responses=True, socket_timeout=0.15,
                                    socket_connect_timeout=0.15, retry=Retry(NoBackoff(), 0)) if redis_url else None
        self.pending, self.flushing = prefix + ":pending", prefix + ":flushing"

    def close(self):
        self.pool.close()
        if self.redis:
            self.redis.close()

    def initialize(self):
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(724110)")
            conn.execute(SCHEMA)

    def sync(self, library: Library, rebuild=False) -> dict:
        """One transaction publishes a complete snapshot, also after offline edits."""
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(724110)")
            previous = dict(conn.execute("SELECT file, version FROM paper_search"))
            changed = []
            papers = library.catalog()
            for paper in papers:
                path = library.pdf_path(paper.file)
                if path is None:
                    raise FileNotFoundError(paper.file)
                info = path.stat()
                version = sha256(repr((paper, info.st_ino, info.st_mtime_ns, info.st_size)).encode()).hexdigest()
                if previous.pop(paper.file, None) == version and not rebuild:
                    continue
                opening = library.opening_text(path)
                changed.append((paper.file, version, paper.title.replace("\x00", ""),
                                paper.authors.replace("\x00", ""), paper.arxiv_id.replace("\x00", ""), opening))
            if rebuild:
                conn.execute("DELETE FROM paper_search")
            elif previous:
                conn.execute("DELETE FROM paper_search WHERE file = ANY(%s)", (list(previous),))
            if changed:
                conn.cursor().executemany(UPSERT, changed)
            return {"total": len(papers), "indexed": len(changed), "removed": len(previous)}

    def find(self, query: str) -> list[str]:
        with self.pool.connection() as conn:
            return [row[0] for row in conn.execute(FIND, {"query": query})]

    def totals(self) -> dict[str, int]:
        with self.pool.connection() as conn:
            return dict(conn.execute("SELECT file, views FROM paper_views"))

    def opened(self, file: str):
        if self.redis is None:
            with self.pool.connection() as conn:
                conn.execute(ADD_VIEWS, (file, 1))
        else:
            self.redis.hincrby(self.pending, file, 1)

    def flush(self) -> int:
        if not self.redis:
            return 0
        pairs = self.redis.eval(ROTATE, 2, self.pending, self.flushing, str(uuid4()))
        if not pairs:
            return 0
        counts = dict(zip(pairs[::2], pairs[1::2]))
        batch = counts.pop("_batch")
        with self.pool.connection() as conn, conn.transaction():
            inserted = conn.execute("INSERT INTO view_batches(id) VALUES (%s) ON CONFLICT DO NOTHING",
                                    (batch,)).rowcount
            if inserted:
                conn.cursor().executemany(ADD_VIEWS, [(file, int(n)) for file, n in counts.items()])
        self.redis.eval(ACK, 1, self.flushing, batch)
        return len(counts) if inserted else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sync", "rebuild", "flush", "watch"])
    args = parser.parse_args()
    settings = Settings.from_env()
    if not settings.postgres_dsn:
        parser.error("Set SCIENCEHELPY_POSTGRES_DSN first")
    store = CatalogStore(settings.postgres_dsn, settings.views_redis_url)
    library, _, _ = create_services(settings)
    try:
        store.initialize()
        while True:
            if args.command != "flush":
                start = perf_counter()
                try:
                    result = store.sync(library, rebuild=args.command == "rebuild")
                    if args.command != "watch" or result["indexed"] or result["removed"]:
                        print(json.dumps({**result, "ms": round(1000*(perf_counter()-start), 1)}), flush=True)
                except (psycopg.Error, OSError, RuntimeError):
                    if args.command != "watch":
                        raise
                    log.exception("Catalog sync failed")
            if args.command in ("flush", "watch"):
                try:
                    rows = store.flush()
                    if rows or args.command == "flush":
                        print(json.dumps({"view_rows": rows}), flush=True)
                except (RedisError, psycopg.Error):
                    if args.command != "watch":
                        raise
                    log.exception("View flush failed")
            if args.command != "watch":
                break
            sleep(5)
    finally:
        store.close()


if __name__ == "__main__":
    main()
