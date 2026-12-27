"""Streaming availability for the titles the report can mention, with change history."""

import logging
from datetime import date, datetime, timedelta

from sqlalchemy import ColumnElement, delete, select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.models import Episode, Movie, StreamingAvailability, StreamingCheck, TvShow, utcnow
from database.repository import ApiCacheStore, recorded_scan
from integrations.http import ApiError
from integrations.tmdb_client import TmdbClient
from integrations.watchmode_client import WatchmodeClient
from services.discovery import WATCHABLE, movie_wanted, passes_filters

log = logging.getLogger(__name__)

# Watchmode's free plan requires cached data to be refreshed or deleted within 30 days.
WATCHMODE_MAX_AGE = timedelta(days=29)  # A day of margin for a daily schedule.


def candidates(session: Session, settings: Settings, today: date) -> list[tuple[str, int]]:
    """(media_type, tmdb_id) for released titles the report can mention."""
    cutoff = today - timedelta(days=settings.lookback_days)
    followed = session.scalars(
        select(TvShow.tmdb_id)
        .join(Episode)
        .where(
            TvShow.plex_present,
            Episode.plex_present.is_(False),
            Episode.season_number > 0,
            Episode.air_date <= today,
        )
    )
    # Titles the report lists as available must keep being rechecked, however old they are.
    listed = set(
        session.scalars(
            select(StreamingAvailability.tmdb_id).where(
                StreamingAvailability.media_type == "movie",
                StreamingAvailability.removed_at.is_(None),
                StreamingAvailability.availability_type.in_(WATCHABLE),
            )
        )
    )
    movies = [
        movie.tmdb_id
        for movie in session.scalars(select(Movie).where(Movie.plex_present.is_(False)))
        if movie.release_date
        and movie.release_date <= today
        and (movie.release_date >= today - timedelta(days=365) or movie.tmdb_id in listed)
        and movie_wanted(settings, movie, today)
    ]
    new_shows = [
        show.tmdb_id
        for show in session.scalars(
            select(TvShow).where(
                TvShow.plex_present.is_(False), TvShow.first_air_date.between(cutoff, today)
            )
        )
        if passes_filters(settings, show.genres, None)
    ]
    found = [("tv", i) for i in followed]
    found += [("movie", i) for i in movies] + [("tv", i) for i in new_shows]
    return list(dict.fromkeys((media, i) for media, i in found if i is not None))


def _offers_for(
    tmdb_id: int, media_type: str, country: str
) -> tuple[ColumnElement[bool], ...]:
    return (
        StreamingAvailability.tmdb_id == tmdb_id,
        StreamingAvailability.media_type == media_type,
        StreamingAvailability.country == country,
    )


def record_availability(
    session: Session,
    media_type: str,
    tmdb_id: int,
    country: str,
    source: str,
    offers: list[tuple[str, str]],
    now: datetime,
) -> None:
    """Diff the offers against what is stored, opening and closing rows."""
    title = _offers_for(tmdb_id, media_type, country)
    check = session.get(StreamingCheck, (tmdb_id, media_type, country))
    baseline = check is None or check.source != source
    if check is None:
        check = StreamingCheck(tmdb_id=tmdb_id, media_type=media_type, country=country)
        session.add(check)
    elif baseline:
        # Providers are named differently per source, so a switch starts from a new baseline.
        session.execute(delete(StreamingAvailability).where(*title))
    check.source = source
    check.last_checked = now

    rows = select(StreamingAvailability).where(*title, StreamingAvailability.removed_at.is_(None))
    active = {
        (r.provider, r.availability_type): r
        for r in session.scalars(rows)
    }
    for provider, availability in offers:
        if not active.pop((provider, availability), None):
            session.add(
                StreamingAvailability(
                    tmdb_id=tmdb_id,
                    media_type=media_type,
                    provider=provider,
                    country=country,
                    availability_type=availability,
                    baseline=baseline,
                    first_seen=now,
                )
            )
    for row in active.values():
        row.removed_at = now


def purge_expired_watchmode_data(session: Session, now: datetime) -> None:
    expired = select(StreamingCheck).where(
        StreamingCheck.source == "watchmode", StreamingCheck.last_checked < now - WATCHMODE_MAX_AGE
    )
    for check in session.scalars(expired):
        title = _offers_for(check.tmdb_id, check.media_type, check.country)
        session.execute(delete(StreamingAvailability).where(*title))
        session.delete(check)


def scan_streaming(
    sessions: sessionmaker[Session],
    tmdb: TmdbClient,
    watchmode: WatchmodeClient | None,
    settings: Settings,
    today: date,
) -> None:
    source = "watchmode" if watchmode else "tmdb"
    country = settings.country.upper()
    with recorded_scan(sessions, "streaming") as scan:
        with sessions.begin() as session:
            purge_expired_watchmode_data(session, utcnow())
        ApiCacheStore(sessions).purge("watchmode:", WATCHMODE_MAX_AGE)
        with sessions() as session:
            checks = {(c.media_type, c.tmdb_id): c for c in session.scalars(
                select(StreamingCheck).where(StreamingCheck.country == country)
            )}
            wanted = candidates(session, settings, today)
        fresh_after = utcnow() - timedelta(days=settings.streaming_recheck_days)
        due = [
            key
            for key in wanted
            if (c := checks.get(key)) is None or c.source != source or c.last_checked < fresh_after
        ]
        # Never-checked titles first, then the stalest.
        due.sort(key=lambda key: checks[key].last_checked if key in checks else datetime.min)

        credits = watchmode.remaining_credits() if watchmode else 0
        for media_type, tmdb_id in due[: settings.streaming_max_titles]:
            try:
                if watchmode:
                    cost = watchmode.lookup_cost(media_type, tmdb_id)
                    if credits < cost:
                        # A cheaper title further down the queue may still fit.
                        scan.fail(f"{media_type} {tmdb_id}", RuntimeError("no Watchmode credits left"))
                        continue
                    credits -= cost
                    offers = watchmode.sources(media_type, tmdb_id, country)
                else:
                    offers = tmdb.watch_providers(media_type, tmdb_id, country)
            except ApiError as error:
                scan.fail(f"{media_type} {tmdb_id}", error)
                continue
            with sessions.begin() as session:
                record_availability(session, media_type, tmdb_id, country, source, offers, utcnow())
            scan.processed += 1
