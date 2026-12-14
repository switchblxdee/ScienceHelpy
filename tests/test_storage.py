from dataclasses import replace
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from redis.exceptions import ConnectionError
from config import Settings
from library import Library
from preview_cache import PreviewCache
from test_web import article
from web import create_app


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = PreviewCache("")
        self.cache.redis = Mock()
        self.page = (Path("test.pdf"), 1, "v1")

    def test_expiring_negative_and_different_page_keys(self):
        self.cache.redis.get.side_effect = [None, None, b"", b"png"]
        with patch("preview_cache.render_pdf_page", return_value=None) as render:
            self.assertEqual(self.cache.get(*self.page), (None, "MISS"))
            self.assertEqual(self.cache.get(*self.page), (None, "HIT"))
            self.assertEqual(self.cache.get(self.page[0], 2, "v1"), (b"png", "HIT"))
            render.assert_called_once()
        key = self.cache.redis.get.call_args_list[0].args[0]
        self.cache.redis.set.assert_called_once_with(key, b"", ex=5)
        self.assertNotEqual(key, self.cache.redis.get.call_args.args[0])

    def test_recheck_after_lock_and_fallback_on_redis_failure(self):
        self.cache.redis.get.side_effect = [None, b"won", ConnectionError()]
        with patch("preview_cache.render_pdf_page", return_value=b"local") as render:
            self.assertEqual(self.cache.get(*self.page), (b"won", "HIT"))
            self.cache.redis.lock.return_value.release.assert_called_once()
            self.assertEqual(self.cache.get(*self.page), (b"local", "ERROR"))
            render.assert_called_once_with(*self.page)

    def test_local_filter_and_sidecar_replacement(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            settings = Settings(path / "pdfs", path / "papers.txt", path / "e.db", "model", "", "")
            client = create_app(settings).test_client()
            (settings.pdf_dir / "one.pdf").write_bytes(article("Model", "Text"))
            self.assertEqual(len(client.get("/api/papers?q=MODEL").json), 1)
            (settings.pdf_dir / "one.meta.json").write_text('["Updated","Author","1234.12345"]')
            self.assertEqual(client.get("/api/papers?q=model").json, [])
            self.assertEqual(client.get("/api/papers?q=1234").json[0]["title"], "Updated")
            self.assertEqual(client.get("/api/papers?q=" + "a"*161).status_code, 400)


@unittest.skipUnless(os.getenv("TEST_POSTGRES_DSN") and os.getenv("TEST_REDIS_URL"),
                     "Set TEST_POSTGRES_DSN and TEST_REDIS_URL for isolated integration tests")
class StorageIntegrationTest(unittest.TestCase):
    def setUp(self):
        from benchmark_catalog import sandbox
        self.store = self.enterContext(sandbox(os.environ["TEST_POSTGRES_DSN"], os.environ["TEST_REDIS_URL"]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = Settings(self.root / "pdfs", self.root / "papers.txt", self.root / "e.db", "", "", "")
        self.library = Library(self.settings.pdf_dir, Mock())
        self.path = self.library.path / "one.pdf"
        self.path.write_bytes(article("Learning Transformers", "Sequence transduction and attention."))

    def test_search_rebuild_deletion_and_refresh(self):
        self.assertEqual(self.store.sync(self.library)["indexed"], 1)
        self.assertEqual(self.store.sync(self.library)["indexed"], 0)
        for query in ("transfomers", "sequence transduction", "transformer", "one.pdf"):
            self.assertEqual(self.store.find(query), ["one.pdf"], query)
        self.path.with_suffix(".meta.json").write_text('["Обучение нейронной сети","Автор","1706.03762"]')
        self.assertEqual(self.store.sync(self.library)["indexed"], 1)
        self.assertEqual(self.store.find("нейронные сети"), ["one.pdf"])
        self.assertEqual(self.store.find("1706.03762"), ["one.pdf"])
        self.store.opened("one.pdf")
        self.store.flush()
        with self.store.pool.connection() as conn:
            conn.execute("DELETE FROM paper_search")
        self.assertEqual(self.store.find("attention"), [])
        self.store.sync(self.library, rebuild=True)
        self.assertEqual(self.store.find("attention"), ["one.pdf"])
        self.assertEqual(self.store.totals(), {"one.pdf": 1})
        self.path.unlink()
        self.assertEqual(self.store.sync(self.library)["removed"], 1)
        self.assertEqual(self.store.find("attention"), [])

    def test_crash_after_commit_and_concurrent_new_opens(self):
        from catalog_store import ACK
        self.store.opened("one.pdf")
        execute = self.store.redis.eval

        def fail_ack(script, *args):
            if script == ACK:
                raise ConnectionError()
            return execute(script, *args)

        with patch.object(self.store.redis, "eval", side_effect=fail_ack), self.assertRaises(ConnectionError):
            self.store.flush()
        self.store.opened("one.pdf")
        self.assertEqual(self.store.flush(), 0)
        self.assertEqual(self.store.totals(), {"one.pdf": 1})
        self.assertEqual(self.store.flush(), 1)
        self.assertEqual(self.store.totals(), {"one.pdf": 2})
        self.assertEqual(self.store.flush(), 0)

    def test_web_search_counts_and_database_failure(self):
        import psycopg
        self.store.sync(self.library)
        with patch("catalog_store.CatalogStore", return_value=self.store):
            client = create_app(replace(self.settings, postgres_dsn="test")).test_client()
        result = client.get("/api/papers?q=transfomers")
        self.assertEqual(result.headers["X-Catalog-Search"], "postgres")
        self.assertEqual(result.json[0]["file"], "one.pdf")
        self.assertEqual(client.get("/assistant/one.pdf").status_code, 200)
        client.head("/assistant/one.pdf")
        self.store.flush()
        self.assertEqual(client.get("/api/papers").json[0]["views"], 1)
        with patch.object(self.store, "find", side_effect=psycopg.OperationalError()):
            result = client.get("/api/papers?q=transformers")
            self.assertEqual(result.headers["X-Catalog-Search"], "local")
            self.assertEqual(result.json[0]["file"], "one.pdf")

    def test_database_failure_leaves_batch_for_retry(self):
        import psycopg
        self.store.opened("one.pdf")
        with patch.object(self.store.pool, "connection", side_effect=psycopg.OperationalError()), \
                self.assertRaises(psycopg.OperationalError):
            self.store.flush()
        self.store.opened("two.pdf")
        self.assertEqual(self.store.flush(), 1)
        self.assertEqual(self.store.flush(), 1)
        self.assertEqual(self.store.totals(), {"one.pdf": 1, "two.pdf": 1})

    def test_preview_miss_hit_and_version_change(self):
        cache = PreviewCache(os.environ["TEST_REDIS_URL"])
        self.addCleanup(cache.redis.close)
        data, status = cache.get(self.path, 1, "first")
        self.assertEqual(status, "MISS")
        self.assertEqual(cache.get(self.path, 1, "first"), (data, "HIT"))
        detail, status = cache.get(self.path, 1, "first", detail=True)
        self.assertEqual(status, "MISS")
        self.assertNotEqual(detail, data)
        self.assertEqual(cache.get(self.path, 1, "first", detail=True), (detail, "HIT"))
        self.assertEqual(cache.get(self.path, 1, "first"), (data, "HIT"))
        self.assertEqual(cache.get(self.path, 1, "second")[1], "MISS")
