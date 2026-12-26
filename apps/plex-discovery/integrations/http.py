"""Shared HTTP behaviour: throttling, retry with back-off, caching and secret-free errors."""

import json
import time
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

import httpx

from database.repository import ApiCacheStore

ATTEMPTS = 4


class ApiError(Exception):
    """A failed API call. The message never contains the URL, which may hold a token."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None and (after := response.headers.get("Retry-After", "")).isdigit():
        return min(float(after), 60.0)
    return float(2**attempt)


class ApiClient:
    def __init__(
        self,
        name: str,
        base_url: str,
        headers: Mapping[str, str],
        cache: ApiCacheStore | None = None,
        min_interval: float = 0.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self._client = httpx.Client(
            base_url=base_url, headers=dict(headers), timeout=30.0, transport=transport
        )
        self._cache = cache
        self._min_interval = min_interval
        self._sleep = sleep
        self._last_request = 0.0

    def get(self, path: str, params: Mapping[str, Any] | None = None, ttl: timedelta | None = None) -> Any:
        """GET a JSON document, served from the cache when it is younger than ttl."""
        key = f"{self.name}:{path}?{json.dumps(params or {}, sort_keys=True)}"
        if self._cache and ttl and (cached := self._cache.get(key, ttl)) is not None:
            return cached
        body = self._request(path, params)
        if self._cache and ttl:
            self._cache.put(key, body)
        return body

    def _request(self, path: str, params: Mapping[str, Any] | None) -> Any:
        for attempt in range(ATTEMPTS):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            response: httpx.Response | None = None
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as error:
                failure = ApiError(f"{self.name} {path}: {type(error).__name__}")
            else:
                if response.is_success:
                    try:
                        return response.json()
                    except ValueError:
                        raise ApiError(f"{self.name} {path}: response was not JSON") from None
                failure = ApiError(
                    f"{self.name} {path}: HTTP {response.status_code}", response.status_code
                )
                if response.status_code != 429 and response.status_code < 500:
                    raise failure
            if attempt == ATTEMPTS - 1:
                raise failure
            self._sleep(_retry_delay(response, attempt))
        raise AssertionError("unreachable")
