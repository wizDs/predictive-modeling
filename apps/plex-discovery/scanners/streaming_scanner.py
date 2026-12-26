"""Streaming availability for the titles the report can mention, with change history."""

import logging
from datetime import date, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.models import Episode, Movie, StreamingAvailability, StreamingCheck, TvShow, utcnow
from database.repository import ApiCacheStore, recorded_scan
from integrations.http import ApiError
from integrations.tmdb_client import TmdbClient
from integrations.watchmode_client import WatchmodeClient
from services.discovery import WATCHABLE

log = logging.getLogger(__name__)

# Watchmode's free plan requires cached data to be refreshed or deleted within 30 days.
WATCHMODE_MAX_AGE = timedelta(days=29)  # A day of margin for a daily schedule.


def candidates(session: Session, settings: Settings, today: date) -> list[tuple[str, int]]:
    """(media_type, tmdb_id) for released titles worth checking."""
    cutoff = today - timedelta(days=settings.lookback_days)
    movies = session.scalars(
        select(Movie.tmdb_id).where(
            Movie.tmdb_id.is_not(None),
            Movie.plex_present.is_(False),
            Movie.release_date.between(today - timedelta(days=365), today),
        )
    )
    new_shows = session.scalars(
        select(TvShow.tmdb_id).where(
            TvShow.tmdb_id.is_not(None),
            TvShow.plex_present.is_(False),
            TvShow.first_air_date.between(cutoff, today),
        )
    )
    followed = session.scalars(
        select(TvShow.tmdb_id)
        .join(Episode)
        .where(
            TvShow.tmdb_id.is_not(None),
            TvShow.plex_present,
            Episode.plex_present.is_(False),
            Episode.air_date.between(cutoff, today),
        )
        .distinct()
    )
    # Titles the report lists as available must keep being rechecked, however old they are.
    listed = session.scalars(
        select(Movie.tmdb_id)
        .join(
            StreamingAvailability,
            (StreamingAvailability.tmdb_id == Movie.tmdb_id)
            & (StreamingAvailability.media_type == "movie"),
        )
        .where(
            Movie.plex_present.is_(False),
            StreamingAvailability.removed_at.is_(None),
            StreamingAvailability.availability_type.in_(WATCHABLE),
        )
        .distinct()
    )
    found = [("tv", i) for i in followed] + [("movie", i) for i in movies] + [("tv", i) for i in new_shows]
    found += [("movie", i) for i in listed]
    return list(dict.fromkeys((media, i) for media, i in found if i is not None))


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
    check = session.get(StreamingCheck, (tmdb_id, media_type, country))
    rows = select(StreamingAvailability).where(
        StreamingAvailability.tmdb_id == tmdb_id,
        StreamingAvailability.media_type == media_type,
        StreamingAvailability.country == country,
    )
    # Providers are named differently per source, so a switch starts from a new baseline.
    if check is not None and check.source != source:
        for row in session.scalars(rows):
            session.delete(row)
        check.source = source
        baseline = True
    else:
        baseline = check is None
    if check is None:
        check = StreamingCheck(
            tmdb_id=tmdb_id, media_type=media_type, country=country, source=source, last_checked=now
        )
        session.add(check)
    check.last_checked = now

    active = {
        (r.provider, r.availability_type): r
        for r in session.scalars(rows.where(StreamingAvailability.removed_at.is_(None)))
    }
    for provider, availability in offers:
        if existing := active.pop((provider, availability), None):
            existing.last_checked = now
        else:
            session.add(
                StreamingAvailability(
                    tmdb_id=tmdb_id,
                    media_type=media_type,
                    provider=provider,
                    country=country,
                    availability_type=availability,
                    baseline=baseline,
                    first_seen=now,
                    last_checked=now,
                )
            )
    for row in active.values():
        row.removed_at = now
        row.last_checked = now


def purge_expired_watchmode_data(session: Session, now: datetime) -> None:
    expired = select(StreamingCheck).where(
        StreamingCheck.source == "watchmode", StreamingCheck.last_checked < now - WATCHMODE_MAX_AGE
    )
    for check in session.scalars(expired):
        session.execute(
            delete(StreamingAvailability).where(
                StreamingAvailability.tmdb_id == check.tmdb_id,
                StreamingAvailability.media_type == check.media_type,
                StreamingAvailability.country == check.country,
            )
        )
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

        for media_type, tmdb_id in due[: settings.streaming_max_titles]:
            try:
                if watchmode:
                    if not watchmode.has_credits():
                        log.warning("Watchmode monthly credits are used up; stopping early")
                        scan.failed += 1
                        break
                    offers = watchmode.sources(media_type, tmdb_id, country)
                else:
                    offers = tmdb.watch_providers(media_type, tmdb_id, country)
            except ApiError as error:
                if error.status in (401, 403):
                    raise  # A bad key or a country outside the plan fails for every title.
                scan.fail(f"{media_type} {tmdb_id}", error)
                continue
            with sessions.begin() as session:
                record_availability(session, media_type, tmdb_id, country, source, offers, utcnow())
            scan.processed += 1
