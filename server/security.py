"""API-key check and a simple per-client rate limiter."""

from __future__ import annotations

import hmac
import threading
import time

from fastapi import Header, HTTPException, Request, status


class RateLimiter:
    """Token bucket per key (client IP). In-memory, so it applies per server process."""

    def __init__(self, rate_per_second: float, burst: int) -> None:
        self.rate = rate_per_second
        self.burst = burst
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            if len(self._buckets) > 10_000:   # keep memory bounded
                self._buckets.clear()
            return True


def make_api_key_dependency(expected_key: str | None):
    """Return a FastAPI dependency that enforces X-API-Key when a key is configured."""

    def check(x_api_key: str | None = Header(default=None)) -> None:
        if expected_key is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, expected_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    return check


def make_rate_limit_dependency(limiter: RateLimiter, trust_proxy: bool):
    def check(request: Request) -> None:
        # Behind Nginx the real client IP is in X-Real-IP (set in our Nginx config).
        # Only trust that header when the app is reachable through the proxy alone,
        # otherwise any client could spoof it to dodge the limit.
        client = request.client.host if request.client else "unknown"
        if trust_proxy:
            client = request.headers.get("x-real-ip") or client
        if not limiter.allow(client):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")

    return check
