import time

import httpx

ATTEMPTS = 5


def split_message(text: str, limit: int) -> list[str]:
    """Split on line breaks into chunks no longer than limit."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        line = line[:limit]
        if current and len(current) + len(line) + 1 > limit:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    return [*chunks, current] if current else chunks


def _retry_after(response: httpx.Response, attempt: int) -> float:
    """Discord sends a Retry-After header; Telegram puts parameters.retry_after in the body."""
    try:
        if header := response.headers.get("Retry-After"):
            return float(header)
        return float(response.json()["parameters"]["retry_after"])
    except (ValueError, KeyError, TypeError):
        return float(2**attempt)


def post_json(channel: str, url: str, payload: dict[str, str]) -> None:
    # The URL contains the secret token, so httpx's own exceptions must not propagate.
    # A long message is several posts in a row, which these services rate-limit.
    for attempt in range(ATTEMPTS):
        try:
            response = httpx.post(url, json=payload, timeout=30)
        except httpx.HTTPError as error:
            raise RuntimeError(f"{channel}: {type(error).__name__}") from None
        if response.status_code != 429 or attempt == ATTEMPTS - 1:
            break
        time.sleep(min(_retry_after(response, attempt), 60.0))
    if not response.is_success:
        raise RuntimeError(f"{channel}: HTTP {response.status_code}")
