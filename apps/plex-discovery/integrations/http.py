"""Shared HTTP behaviour: throttling, retry with back-off, caching and secret-free errors."""

import json
import time
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

import httpx

from database.repository import ApiCacheStore

ATTEMPTS = 5


class ApiError(Exception):
    """A failed API call. The message never contains the URL, which may hold a token."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class AuthError(Exception):
    """Rejected credentials or plan. Not an ApiError: it fails every title, so it ends a scan."""


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    """The server's Retry-After header (Telegram: a body field), else exponential back-off."""
    delay = float(2**attempt)
    if response is not None:
        try:
            if header := response.headers.get("Retry-After"):
                delay = float(header)
            else:
                delay = float(response.json()["parameters"]["retry_after"])
        except (ValueError, KeyError, TypeError):
            pass
    return min(delay, 60.0)


def _transient(status: int) -> bool:
    return status == 429 or status >= 500


def send_with_retry(
    send: Callable[[], httpx.Response],
    what: str,
    sleep: Callable[[float], None],
    retry: Callable[[int], bool] = _transient,
    retry_errors: type[httpx.TransportError] | tuple[type[httpx.TransportError], ...] = (
        httpx.TransportError
    ),
) -> httpx.Response:
    """Return the first successful response; raise ApiError or AuthError otherwise."""
    for attempt in range(ATTEMPTS):
        response: httpx.Response | None = None
        try:
            response = send()
        except httpx.TransportError as error:
            failure = ApiError(f"{what}: {type(error).__name__}")
            if not isinstance(error, retry_errors):
                raise failure from None
        else:
            if response.is_success:
                return response
            status = response.status_code
            if status in (401, 403):
                raise AuthError(f"{what}: HTTP {status}")
            failure = ApiError(f"{what}: HTTP {status}", status)
            if not retry(status):
                raise failure
        if attempt == ATTEMPTS - 1:
            break
        sleep(_retry_delay(response, attempt))
    raise failure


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

    def is_cached(self, path: str, params: Mapping[str, Any], ttl: timedelta) -> bool:
        return self._cache is not None and self._cache.get(self._key(path, params), ttl) is not None

    def _key(self, path: str, params: Mapping[str, Any] | None) -> str:
        return f"{self.name}:{path}?{json.dumps(params or {}, sort_keys=True)}"

    def get(self, path: str, params: Mapping[str, Any] | None = None, ttl: timedelta | None = None) -> Any:
        """GET a JSON document, served from the cache when it is younger than ttl."""
        key = self._key(path, params)
        if self._cache and ttl and (cached := self._cache.get(key, ttl)) is not None:
            return cached
        body = self._request(path, params)
        if self._cache and ttl:
            self._cache.put(key, body)
        return body

    def _request(self, path: str, params: Mapping[str, Any] | None) -> Any:
        def send() -> httpx.Response:
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            return self._client.get(path, params=params)

        response = send_with_retry(send, f"{self.name} {path}", self._sleep)
        try:
            return response.json()
        except ValueError:
            raise ApiError(f"{self.name} {path}: response was not JSON") from None
