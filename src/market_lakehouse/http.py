"""One polite HTTP client for every source: throttled, retried, and never logs a secret."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping

import requests

log = logging.getLogger(__name__)
RETRY_STATUS = {429, 500, 502, 503, 504}
SECRET_PARAMS = {"api_key", "apikey", "token"}


class SourceError(RuntimeError):
    """The source answered, but not with data (bad key, unknown ticker, quota reached)."""


def redact(params: Mapping[str, object] | None) -> dict[str, object]:
    """Request params as they may be stored in landing files: secrets removed."""
    return {k: v for k, v in (params or {}).items() if k.lower() not in SECRET_PARAMS}


class Client:
    """requests.Session with a minimum gap between calls and backoff on 429/5xx."""

    def __init__(
        self,
        min_interval: float = 0.0,
        headers: Mapping[str, str] | None = None,
        retries: int = 4,
        timeout: float = 30.0,
        session: requests.Session | None = None,
        sleep=time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update(headers or {})
        self._sleep = sleep
        self._last = 0.0

    def _throttle(self) -> None:
        wait = self._last + self.min_interval - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last = time.monotonic()

    def get(self, url: str, params: Mapping[str, object] | None = None) -> requests.Response:
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.retries:
                    raise
                log.warning("GET %s failed (%s), retrying", url, type(exc).__name__)
                self._sleep(2**attempt)
                continue
            if resp.status_code in RETRY_STATUS and attempt < self.retries:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 2**attempt
                log.warning("GET %s -> %s, retrying in %.0fs", url, resp.status_code, delay)
                self._sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        raise AssertionError("unreachable")
