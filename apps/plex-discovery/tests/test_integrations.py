from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

from conftest import fake_api
from integrations.http import ApiError, AuthError
from integrations.plex_client import PlexClient, parse_guids
from integrations.tmdb_client import TmdbClient
from integrations.watchmode_client import WatchmodeClient
from notifications.webhook import post_json, split_message


def test_parse_guids() -> None:
    assert parse_guids(["plex://movie/abc", "imdb://tt0133093", "tmdb://603"]) == ("tt0133093", 603)
    legacy = ["com.plexapp.agents.themoviedb://603?lang=en"]
    assert parse_guids(legacy) == (None, 603)
    assert parse_guids(["com.plexapp.agents.imdb://tt1?lang=da"]) == ("tt1", None)


def test_plex_episodes_are_attached_to_their_show() -> None:
    show = SimpleNamespace(
        ratingKey=7, title="Severance", originalTitle=None, year=2022, guid="plex://show/x",
        guids=[SimpleNamespace(id="tmdb://95396")], originallyAvailableAt=None, genres=[],
        audienceRating=None, rating=8.4, leafCount=1, viewedLeafCount=1,
    )
    episode = SimpleNamespace(
        grandparentRatingKey=7, parentIndex=1, index=2, title="Half Loop",
        originallyAvailableAt=None, viewCount=1,
    )
    section = SimpleNamespace(type="show", all=lambda: [show], searchEpisodes=lambda: [episode])
    client = PlexClient.__new__(PlexClient)
    client._server = SimpleNamespace(library=SimpleNamespace(sections=lambda: [section]))  # type: ignore[assignment]

    [result] = client.shows()

    assert (result.tmdb_id, result.watched, result.rating) == (95396, True, 8.4)
    assert [(e.season_number, e.episode_number) for e in result.episodes] == [(1, 2)]
    assert show._autoReload is False and episode._autoReload is False


def test_retries_rate_limit_then_caches(sessions: sessionmaker[Session]) -> None:
    calls: list[str] = []
    answers = iter([httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200, json=[1])])
    api = fake_api(sessions, {"/x": lambda _: next(answers)}, calls)
    from datetime import timedelta

    assert api.get("/x", ttl=timedelta(hours=1)) == [1]
    assert api.get("/x", ttl=timedelta(hours=1)) == [1]
    assert len(calls) == 2


def test_client_errors_are_not_retried(sessions: sessionmaker[Session]) -> None:
    calls: list[str] = []
    api = fake_api(sessions, {}, calls)
    with pytest.raises(ApiError) as error:
        api.get("/missing", {"api_key": "secret"})
    assert error.value.status == 404 and "secret" not in str(error.value)
    assert len(calls) == 1


def test_tmdb_watch_providers(sessions: sessionmaker[Session]) -> None:
    body = {"results": {"DK": {"flatrate": [{"provider_name": "Netflix"}], "rent": [{"provider_name": "Viaplay"}]},
                        "US": {"flatrate": [{"provider_name": "Hulu"}]}}}
    tmdb = TmdbClient(fake_api(sessions, {"/movie/1/watch/providers": body}))
    assert tmdb.watch_providers("movie", 1, "DK") == [("Netflix", "sub"), ("Viaplay", "rent")]


def test_watchmode_sources_and_quota(sessions: sessionmaker[Session]) -> None:
    routes: dict[str, Any] = {
        "/search/": {"title_results": [{"id": 42}]},
        "/title/42/sources/": [
            {"name": "Netflix", "type": "sub", "region": "DK"},
            {"name": "Netflix", "type": "sub", "region": "DK"},
            {"name": "Hulu", "type": "sub", "region": "US"},
        ],
        "/status/": {"quota": 2500, "quotaUsed": 2499},
    }
    client = WatchmodeClient(fake_api(sessions, routes))
    assert client.sources("movie", 1, "DK") == [("Netflix", "sub")]
    assert client.remaining_credits() == 1


def test_split_message() -> None:
    assert split_message("aaaa\nbbbb\ncc", 7) == ["aaaa", "bbbb\ncc"]


def test_webhook_waits_out_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([httpx.Response(429, headers={"Retry-After": "0.5"}), httpx.Response(204)])
    delays: list[float] = []
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr("time.sleep", delays.append)
    post_json("discord", "http://test", {"content": "x"})
    assert delays == [0.5]


def test_webhook_reads_telegram_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    limited = httpx.Response(429, json={"parameters": {"retry_after": 30}})
    answers = iter([limited, httpx.Response(200)])
    delays: list[float] = []
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr("time.sleep", delays.append)
    post_json("telegram", "http://test", {"text": "x"})
    assert delays == [30.0]


def test_rejected_credentials_are_not_a_per_title_error(sessions: sessionmaker[Session]) -> None:
    api = fake_api(sessions, {"/x": lambda _: httpx.Response(401)})
    with pytest.raises(AuthError):
        api.get("/x")


@pytest.mark.parametrize(
    ("error", "attempts"), [(httpx.ReadTimeout, 1), (httpx.ConnectError, 5)]
)
def test_webhook_only_resends_what_cannot_have_arrived(
    monkeypatch: pytest.MonkeyPatch, error: type[httpx.TransportError], attempts: int
) -> None:
    calls: list[int] = []

    def post(*args: object, **kwargs: object) -> httpx.Response:
        calls.append(1)
        raise error("boom")

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises(ApiError):
        post_json("discord", "http://test", {"content": "x"})
    assert len(calls) == attempts
