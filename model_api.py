"""HTTP transport and free OpenRouter retrieval endpoints."""

from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from hashlib import sha256
import logging
from math import hypot, isfinite
from threading import Lock, local
from time import monotonic

import requests

logger = logging.getLogger(__name__)
_connections = local()


class ProviderError(RuntimeError):
    pass


def post_json(url: str, key: str, payload: dict, timeout: tuple[int, int] = (5, 30)) -> dict:
    try:
        if not hasattr(_connections, "session"):
            _connections.session = requests.Session()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        response = _connections.session.post(url, headers=headers, json=payload,
                                             timeout=timeout, allow_redirects=False)
        if response.status_code != 200:
            raise ProviderError(f"Provider returned HTTP {response.status_code}")
        result = response.json()
    except (requests.RequestException, ValueError) as error:
        raise ProviderError("Provider request failed") from error
    if not isinstance(result, dict):
        raise ProviderError("Invalid provider response")
    return result


EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b:free"
RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b:free"
DIMENSIONS = 1024
BATCH = 64
MAX_BATCHES = 4
CACHE_SIZE = 4096  # 16 MiB of float32 data, bounded per process.


def _indexed(data, field, size):
    rows = data.get(field)
    if not isinstance(rows, list) or len(rows) != size:
        raise ProviderError("Incomplete retrieval response")
    if any(not isinstance(row, dict) or type(row.get("index")) is not int for row in rows):
        raise ProviderError("Invalid retrieval index")
    if {r["index"] for r in rows} != set(range(size)):
        raise ProviderError("Unexpected retrieval indices")
    return rows


def _normalized(values):
    if (not isinstance(values, list) or len(values) != DIMENSIONS
            or not all(type(v) in (float, int) for v in values)):
        raise ProviderError("Invalid embedding")
    try:
        norm = hypot(*values)
    except OverflowError as error:
        raise ProviderError("Invalid embedding magnitude") from error
    if not isfinite(norm) or not norm:
        raise ProviderError("Invalid embedding magnitude")
    return array("f", (v / norm for v in values))


class OpenRouterRAG:
    """Only free retrieval models. Never send raw documents to the chat endpoint."""

    def __init__(self, key: str):
        self._key = key
        self._cache = OrderedDict()
        self._pending = set()
        self._lock = Lock()
        self._retry_after = {}
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pdf-embeddings")

    @property
    def batch_capacity(self):
        return MAX_BATCHES * BATCH

    def _post(self, endpoint, payload, timeout):
        with self._lock:
            if self._retry_after.get(endpoint, 0) > monotonic():
                raise ProviderError("Retrieval endpoint cooling down")
        try:
            return post_json(f"https://openrouter.ai/api/v1/{endpoint}", self._key,
                             payload, timeout=(3, timeout))
        except ProviderError:
            with self._lock:
                self._retry_after[endpoint] = monotonic() + 30
            raise

    def _embed_batch(self, texts, kind):
        data = self._post("embeddings", {
            "model": EMBED_MODEL, "input": texts, "input_type": kind,
            "encoding_format": "float", "dimensions": DIMENSIONS,
        }, 12 if kind == "passage" else 5)
        rows = _indexed(data, "data", len(texts))
        return [_normalized(r.get("embedding")) for r in sorted(rows, key=lambda row: row["index"])]

    def _index_batch(self, batch):
        try:
            vectors = self._embed_batch(list(batch.values()), "passage")
            with self._lock:
                self._cache.update(zip(batch, vectors))
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        except ProviderError as error:
            logger.warning("PDF embeddings unavailable: %s", error)
        finally:
            with self._lock:
                self._pending.difference_update(batch)

    def embed(self, texts, queries, order):
        # Caching by content also handles a PDF replaced under the same name.
        # Neither the questions nor the source text are retained in this cache.
        keys = [sha256(t.encode()).digest() for t in texts]
        missing = {}
        with self._lock:
            budget = min(self.batch_capacity, 2 * self.batch_capacity - len(self._pending))
            for i in order:
                key = keys[i]
                if key in self._cache:
                    self._cache.move_to_end(key)
                elif key not in self._pending and len(missing) < budget:
                    missing[key] = texts[i]
            self._pending.update(missing)
        deadline = monotonic() + 12
        items = list(missing.items())
        jobs = [self._workers.submit(self._index_batch, dict(items[i:i + BATCH]))
                for i in range(0, len(items), BATCH)]
        try:
            query_vectors = self._embed_batch(list(queries), "query")
        except ProviderError as error:
            logger.warning("Query embeddings unavailable: %s", error)
            query_vectors = []
        # Bound first-turn latency. Slow batches may still populate the cache
        # for the next turn. Never hold the cache lock while waiting for I/O.
        if jobs and query_vectors:
            wait(jobs, timeout=max(0, deadline - monotonic()))
        with self._lock:
            vectors = {i: self._cache[key] for i, key in enumerate(keys) if key in self._cache}
        return vectors, query_vectors

    def rerank(self, query, documents):
        try:
            data = self._post("rerank", {
                "model": RERANK_MODEL, "query": query, "documents": documents, "top_n": len(documents),
            }, 6)
            rows = _indexed(data, "results", len(documents))
            for row in rows:
                score = row.get("relevance_score")
                if type(score) not in (int, float) or not isfinite(score):
                    raise ProviderError("Invalid relevance score")
            return [r["index"] for r in sorted(rows, key=lambda r: -r["relevance_score"])]
        except (ProviderError, OverflowError) as error:
            logger.warning("Reranking unavailable, keeping RRF order: %s", error)
            return list(range(len(documents)))
