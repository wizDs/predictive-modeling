import time

import httpx

from integrations.http import send_with_retry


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
    # Retry only when the message cannot have been delivered: rate limited, or never connected.
    # After a read timeout or a server error it may already have arrived.
    send_with_retry(
        lambda: httpx.post(url, json=payload, timeout=30),
        channel,
        time.sleep,
        retry=lambda status: status == 429,
        retry_errors=(httpx.ConnectError, httpx.ConnectTimeout),
    )
