from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.connection import connect
from database.repository import ApiCacheStore
from integrations.http import ApiClient

TODAY = date(2026, 6, 15)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, database_path=tmp_path / "db.sqlite", report_dir=tmp_path / "reports")  # type: ignore[call-arg]


@pytest.fixture
def sessions(settings: Settings) -> sessionmaker[Session]:
    return connect(settings.database_path)


def fake_api(
    sessions: sessionmaker[Session], routes: dict[str, Any], calls: list[str] | None = None
) -> ApiClient:
    """An ApiClient whose responses come from a {path: body or function(request)} table."""

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if calls is not None:
            calls.append(path)
        if path not in routes:
            return httpx.Response(404)
        body = routes[path]
        answer: Callable[..., Any] | Any = body(request) if callable(body) else body
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    return ApiClient(
        "test",
        "http://test",
        {},
        ApiCacheStore(sessions),
        transport=httpx.MockTransport(handle),
        sleep=lambda _: None,
    )
