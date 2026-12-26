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
        try:
            delay = float(response.headers.get("Retry-After", ""))
        except ValueError:
            delay = float(2**attempt)
        time.sleep(min(delay, 60.0))
    if not response.is_success:
        raise RuntimeError(f"{channel}: HTTP {response.status_code}")
