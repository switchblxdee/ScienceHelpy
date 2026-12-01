"""Optional shared cache for rendered PDF previews."""

from hashlib import sha256
import logging
from pathlib import Path

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from library import render_pdf_page

log = logging.getLogger(__name__)


class PreviewCache:
    def __init__(self, url: str, ttl: int = 300):
        self.redis = Redis.from_url(url, socket_timeout=0.07, socket_connect_timeout=0.07,
                                    retry=Retry(NoBackoff(), 0)) if url else None
        self.ttl = ttl

    def get(self, path: Path, page: int, revision: str) -> tuple[bytes | None, str]:
        if self.redis is None:
            return render_pdf_page(path, page, revision), "BYPASS"
        fingerprint = sha256(f"{path.resolve()}\0{revision}".encode()).hexdigest()
        key = f"sciencehelpy:pdf-preview:v1:{fingerprint}"
        try:
            cached = self.redis.get(key)
        except RedisError as error:
            log.warning("Redis preview read failed: %s", type(error).__name__)
            return render_pdf_page(path, page, revision), "ERROR"
        if cached is not None:
            return cached, "HIT"
        data = render_pdf_page(path, page, revision)
        if data and len(data) <= 1024 * 1024:
            try:
                self.redis.set(key, data, ex=self.ttl)
            except RedisError as error:
                log.warning("Redis preview write failed: %s", type(error).__name__)
                return data, "ERROR"
        return data, "MISS"
