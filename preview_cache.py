"""Optional shared cache for rendered PDF previews."""

from hashlib import sha256
import logging
from pathlib import Path
from random import uniform

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from library import render_pdf_detail, render_pdf_page

log = logging.getLogger(__name__)


class PreviewCache:
    def __init__(self, url: str, ttl: int = 300):
        self.redis = Redis.from_url(url, socket_timeout=0.45, socket_connect_timeout=0.07,
                                    retry=Retry(NoBackoff(), 0)) if url else None
        self.ttl = ttl

    def get(self, path: Path, page: int, revision: str, *, detail: bool = False) -> tuple[bytes | None, str]:
        render = render_pdf_detail if detail else render_pdf_page
        if detail:
            revision += "-detail"
        if self.redis is None:
            return render(path, page, revision), "BYPASS"
        fingerprint = sha256(f"{path.resolve()}\0{page}\0{revision}".encode()).hexdigest()
        key = f"sciencehelpy:pdf-preview:v2:{fingerprint}"
        try:
            cached = self.redis.get(key)
            if cached is not None:
                return cached or None, "HIT"
            # Bound the wait. Redis-py releases the lease only for its owner.
            lock = self.redis.lock(key + ":lock", timeout=5, blocking_timeout=0.4, sleep=0.02)
            if not lock.acquire():
                return render(path, page, revision), "BYPASS"
            try:
                cached = self.redis.get(key)
                if cached is not None:
                    return cached or None, "HIT"
                data = render(path, page, revision)
                if data is None:
                    self.redis.set(key, b"", ex=5)
                elif len(data) <= 1024 * 1024:
                    self.redis.set(key, data, ex=max(1, round(self.ttl * uniform(0.8, 1.2))))
                return data, "MISS"
            finally:
                lock.release()
        except RedisError as error:
            log.warning("Redis preview unavailable: %s", type(error).__name__)
            return render(path, page, revision), "ERROR"
