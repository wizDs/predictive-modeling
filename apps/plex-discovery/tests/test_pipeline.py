"""End to end: fake Plex library + fake TMDb -> database -> report -> notification."""

from datetime import date, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from conftest import TODAY, fake_api
from database.models import (
    ApiCache,
    Episode,
    Movie,
    ScanHistory,
    StreamingAvailability,
    StreamingCheck,
    TvShow,
    utcnow,
)
from integrations.plex_client import PlexEpisode, PlexMovie, PlexShow
from database.repository import ApiCacheStore
from integrations.tmdb_client import TmdbClient
from integrations.watchmode_client import WatchmodeClient
from scanners.movie_scanner import discover_movies, sync_plex_movies
from scanners.streaming_scanner import candidates, record_availability, scan_streaming
from scanners.tv_scanner import discover_shows, monitor_shows, sync_plex_shows
from services.discovery import Report, build_report
from services.reporting import notify, write_report


def day(offset: int) -> str:
    return (TODAY + timedelta(days=offset)).isoformat()


class FakePlex:
    def __init__(self) -> None:
        self.movie_list = [
            PlexMovie("Owned Film", None, 2026, "tt100", None, None, None, None, None, "1080", True)
        ]
        self.show_list = [
            PlexShow("Followed", None, 2024, "tt200", None, None, None, None, False,
                     [PlexEpisode(1, 1, "Pilot", date(2024, 1, 1), True)])
        ]

    def movies(self) -> list[PlexMovie]:
        return self.movie_list

    def shows(self) -> list[PlexShow]:
        return self.show_list


def movie(tmdb_id: int, title: str, released: str, imdb_id: str) -> dict[str, Any]:
    return {"id": tmdb_id, "title": title, "release_date": released, "imdb_id": imdb_id,
            "genres": [{"name": "Drama"}], "vote_average": 7.0}


def episode(number: int, season: int, airs: str | None) -> dict[str, Any]:
    return {"id": season * 100 + number, "season_number": season, "episode_number": number,
            "name": f"Part {number}", "air_date": airs}


ROUTES: dict[str, Any] = {
    "/discover/movie": {"results": [{"id": 1}, {"id": 2}, {"id": 3}], "total_pages": 1},
    "/movie/1": movie(1, "Owned Film", day(-10), "tt100"),
    "/movie/2": movie(2, "Fresh Film", day(-5), "tt101"),
    "/movie/3": movie(3, "Future Film", day(30), "tt102"),
    "/discover/tv": {"results": [], "total_pages": 1},
    "/find/tt200": {"tv_results": [{"id": 9}]},
    "/tv/9": {
        "name": "Followed", "first_air_date": "2024-01-01", "status": "Returning Series",
        "external_ids": {"imdb_id": "tt200"}, "genres": [],
        "seasons": [
            {"season_number": 0, "air_date": "2023-01-01"},
            {"season_number": 1, "air_date": "2024-01-01"},
            {"season_number": 2, "air_date": day(-7)},
            {"season_number": 3, "air_date": None},
        ],
    },
    "/tv/9/season/1": {"season_number": 1, "episodes": [episode(1, 1, "2024-01-01")]},
    "/tv/9/season/2": {"season_number": 2, "episodes": [episode(1, 2, day(-7)), episode(2, 2, day(7)), episode(3, 2, None)]},
    "/tv/9/season/3": {"season_number": 3, "episodes": []},
    "/movie/2/watch/providers": {"results": {"DK": {"flatrate": [{"provider_name": "Netflix"}]}}},
    "/tv/9/watch/providers": {"results": {"DK": {"flatrate": [{"provider_name": "Max"}]}}},
}


def full_scan(sessions: sessionmaker[Session], settings: Settings, plex: FakePlex) -> TmdbClient:
    tmdb = TmdbClient(fake_api(sessions, ROUTES))
    sync_plex_movies(sessions, plex)  # type: ignore[arg-type]
    sync_plex_shows(sessions, plex)  # type: ignore[arg-type]
    discover_movies(sessions, tmdb, settings, TODAY)
    monitor_shows(sessions, tmdb)
    discover_shows(sessions, tmdb, settings, TODAY)
    scan_streaming(sessions, tmdb, None, settings, TODAY)
    return tmdb


def titles(report: Report, section: str) -> list[str]:
    return [f.title for f in report.findings if f.section == section]


def test_full_pipeline(sessions: sessionmaker[Session], settings: Settings) -> None:
    plex = FakePlex()
    full_scan(sessions, settings, plex)
    full_scan(sessions, settings, plex)  # Rescanning must not duplicate anything.

    with sessions() as session:
        for model, expected in ((Movie, 3), (TvShow, 1), (Episode, 4), (StreamingAvailability, 2)):
            assert session.scalar(select(func.count()).select_from(model)) == expected
        statuses = set(session.scalars(select(ScanHistory.status)))
        assert statuses == {"success"}
        report = build_report(session, settings, TODAY)

    assert report.warnings == []
    assert titles(report, "new_movies") == ["Fresh Film (2026)"]
    assert titles(report, "upcoming_movies") == ["Future Film (2026)"]
    assert titles(report, "new_episodes") == ["Followed (2024) S02E01 - Part 1"]
    assert titles(report, "upcoming_episodes") == ["Followed (2024) S02E02 - Part 2"]
    assert titles(report, "new_seasons") == ["Followed (2024), season 2"]
    assert titles(report, "upcoming_seasons") == ["Followed (2024), season 3"]
    assert sorted(titles(report, "missing")) == ["Followed (2024) S02E01 - Part 1", "Fresh Film (2026)"]
    assert titles(report, "streaming_news") == []  # First check of a title is only a baseline.

    sent: list[str] = []
    senders = {"test": lambda subject, text, html: sent.append(text)}
    assert notify(sessions, report, senders, TODAY)
    assert notify(sessions, report, senders, TODAY)
    assert len(sent) == 1 and "Fresh Film" in sent[0] and "Netflix (stream)" in sent[0]

    first = write_report(sessions, report, settings.report_dir, TODAY)
    second = write_report(sessions, report, settings.report_dir, TODAY)
    assert first != second
    assert "class='new'" in first.read_text(encoding="utf-8")
    assert "class='new'" not in second.read_text(encoding="utf-8")


def test_removed_from_plex_and_added_episode(sessions: sessionmaker[Session], settings: Settings) -> None:
    plex = FakePlex()
    full_scan(sessions, settings, plex)
    plex.movie_list = []
    plex.show_list[0].episodes.append(PlexEpisode(2, 1, None, None, False))
    full_scan(sessions, settings, plex)

    with sessions() as session:
        report = build_report(session, settings, TODAY)
    assert "Owned Film (2026)" in titles(report, "new_movies")
    assert titles(report, "new_episodes") == []


def test_streaming_changes_become_news(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    with sessions.begin() as session:
        record_availability(session, "movie", 2, "DK", "tmdb", [("Disney+", "sub")], utcnow())
    with sessions() as session:
        report = build_report(session, settings, date.today())
    assert titles(report, "streaming_news") == [
        "Fresh Film (2026): left Netflix",
        "Fresh Film (2026): now on Disney+",
    ]


def test_failing_notification_is_retried_later(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    with sessions() as session:
        report = build_report(session, settings, TODAY)

    def broken(subject: str, text: str, html: str) -> None:
        raise RuntimeError("down")

    sent: list[str] = []
    assert not notify(sessions, report, {"test": broken}, TODAY)
    assert notify(sessions, report, {"test": lambda s, t, h: sent.append(t)}, TODAY)
    assert sent


def test_postponed_movie_and_dropped_episode_are_not_new(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    routes = dict(ROUTES)
    full_scan(sessions, settings, FakePlex())

    routes["/discover/movie"] = {"results": [], "total_pages": 1}
    routes["/movie/3"] = movie(3, "Future Film", day(400), "tt102")
    routes["/tv/9/season/2"] = {"season_number": 2, "episodes": [episode(1, 2, day(-7))]}
    with sessions.begin() as session:
        session.query(ApiCache).delete()
    tmdb = TmdbClient(fake_api(sessions, routes))
    discover_movies(sessions, tmdb, settings, TODAY)
    monitor_shows(sessions, tmdb)

    with sessions() as session:
        report = build_report(session, settings, TODAY + timedelta(days=31))
    assert "Future Film (2027)" not in titles(report, "new_movies")
    assert titles(report, "new_episodes") == ["Followed (2024) S02E01 - Part 1"]


def test_min_votes_applies_after_release(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    with sessions.begin() as session:
        session.query(Movie).update({Movie.vote_count: 3})
    with sessions() as session:
        report = build_report(session, settings.model_copy(update={"min_votes": 500}), TODAY)
    assert titles(report, "new_movies") == []
    assert titles(report, "upcoming_movies") == ["Future Film (2026)"]


def test_old_offers_are_rechecked_and_expire(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    much_later = TODAY + timedelta(days=500)
    with sessions() as session:
        assert ("movie", 2) in candidates(session, settings, much_later)
        report = build_report(session, settings, date.today() + timedelta(days=500))
    assert titles(report, "missing") == []


def test_expired_watchmode_cache_is_deleted(sessions: sessionmaker[Session]) -> None:
    store = ApiCacheStore(sessions)
    store.put("watchmode:/a", 1)
    store.put("tmdb:/a", 1)
    store.purge("watchmode:", timedelta(0))
    with sessions() as session:
        assert list(session.scalars(select(ApiCache.key))) == ["tmdb:/a"]


def test_movie_deleted_on_tmdb_is_not_new(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    routes = {k: v for k, v in ROUTES.items() if k != "/movie/3"}
    routes["/discover/movie"] = {"results": [], "total_pages": 1}
    with sessions.begin() as session:
        session.query(ApiCache).delete()
    discover_movies(sessions, TmdbClient(fake_api(sessions, routes)), settings, TODAY)

    with sessions() as session:
        report = build_report(session, settings, TODAY + timedelta(days=31))
        assert set(session.scalars(select(ScanHistory.status))) == {"success"}
    assert "Future Film (2026)" not in titles(report, "new_movies")


def test_rent_only_movies_are_not_rechecked_forever(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    full_scan(sessions, settings, FakePlex())
    with sessions.begin() as session:
        record_availability(session, "movie", 2, "DK", "tmdb", [("Viaplay", "rent")], utcnow())
    with sessions() as session:
        assert ("movie", 2) not in candidates(session, settings, TODAY + timedelta(days=500))


def test_movie_genre_names_match_tv_genres(sessions: sessionmaker[Session], settings: Settings) -> None:
    full_scan(sessions, settings, FakePlex())
    with sessions.begin() as session:
        session.add(TvShow(title="Space", genres="Sci-Fi & Fantasy", first_air_date=TODAY))
    with sessions() as session:
        report = build_report(session, settings.model_copy(update={"genres": "Science Fiction"}), TODAY)
    assert titles(report, "new_series") == ["Space"]


def test_postponed_new_series_is_refreshed(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    routes = dict(ROUTES)
    routes["/discover/tv"] = {"results": [{"id": 5}], "total_pages": 1}
    routes["/tv/5"] = {"name": "Later", "first_air_date": day(10), "seasons": []}
    discover_shows(sessions, TmdbClient(fake_api(sessions, routes)), settings, TODAY)

    routes["/discover/tv"] = {"results": [], "total_pages": 1}
    routes["/tv/5"] = {"name": "Later", "first_air_date": day(400), "seasons": []}
    with sessions.begin() as session:
        session.query(ApiCache).delete()
    discover_shows(sessions, TmdbClient(fake_api(sessions, routes)), settings, TODAY)

    with sessions() as session:
        report = build_report(session, settings, TODAY + timedelta(days=11))
    assert titles(report, "new_series") == []


def test_watchmode_spends_the_last_credits_on_cached_ids(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    with sessions.begin() as session:
        for tmdb_id in (1, 2):
            session.add(Movie(tmdb_id=tmdb_id, title=f"Film {tmdb_id}", release_date=TODAY))
    routes: dict[str, Any] = {
        "/status/": {"quota": 10, "quotaUsed": 8},
        "/search/": {"title_results": [{"id": 42}]},
        "/title/42/sources/": [],
    }
    watchmode = WatchmodeClient(fake_api(sessions, routes))
    for tmdb_id in (1, 2):
        watchmode.sources("movie", tmdb_id, "US")  # Resolves and caches both IDs.

    tmdb = TmdbClient(fake_api(sessions, {}))
    scan_streaming(sessions, tmdb, watchmode, settings, TODAY)

    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(StreamingCheck)) == 2


def test_series_behind_are_listed_however_old_the_episodes(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    full_scan(sessions, settings, FakePlex())
    much_later = TODAY + timedelta(days=400)
    with sessions() as session:
        report = build_report(session, settings, much_later)
        assert ("tv", 9) in candidates(session, settings, much_later)

    assert titles(report, "new_episodes") == []
    assert titles(report, "behind") == ["Followed (2024): 2 episodes, S02E01 to S02E02"]
