"""Movies: sync the Plex library, then discover recent and upcoming releases on TMDb."""

from datetime import date, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.models import Movie
from database.repository import recorded_scan
from integrations.http import ApiError
from integrations.plex_client import PlexClient, PlexMovie
from integrations.tmdb_client import TmdbClient, parse_date
from services.matching import MatchIndex


def sync_plex_movies(sessions: sessionmaker[Session], plex: PlexClient) -> None:
    with recorded_scan(sessions, "plex_movies") as scan:
        # Read everything first: a failed listing must not mark the library as removed.
        items = plex.movies()
        with sessions.begin() as session:
            apply_plex_movies(session, items)
        scan.processed = len(items)


def apply_plex_movies(session: Session, items: list[PlexMovie]) -> None:
    rows = list(session.scalars(select(Movie)))
    index = MatchIndex(rows)
    present: set[Movie] = set()
    for item in items:
        candidate = Movie(**vars(item), plex_present=True)
        row = index.find(candidate)
        if row is None:
            row = candidate
            session.add(row)
            index.add(row)
        else:
            for name, value in vars(item).items():
                if value is not None:
                    setattr(row, name, value)
            row.plex_present = True
        present.add(row)
    for row in rows:
        if row not in present:
            row.plex_present = False


def discover_movies(
    sessions: sessionmaker[Session], tmdb: TmdbClient, settings: Settings, today: date
) -> None:
    with recorded_scan(sessions, "movie_discovery") as scan:
        recent = tmdb.discover(
            "movie",
            today - timedelta(days=settings.lookback_days),
            today,
            settings.discover_pages,
            settings.min_votes,
        )
        # Upcoming titles have no votes yet, so the vote filter is not applied to them.
        upcoming = tmdb.discover(
            "movie",
            today + timedelta(days=1),
            today + timedelta(days=settings.horizon_days),
            settings.discover_pages,
        )
        ids = dict.fromkeys(result["id"] for results in (recent, upcoming) for result in results)
        with sessions() as session:
            rows = list(session.scalars(select(Movie)))
            index = MatchIndex(rows)
            # Re-fetch stored recent and upcoming movies too: a postponed premiere drops out of
            # both discover windows and would otherwise keep its old date.
            cutoff = today - timedelta(days=settings.lookback_days)
            for stored in rows:
                released = stored.release_date
                if stored.tmdb_id and not stored.plex_present and released and released >= cutoff:
                    ids[stored.tmdb_id] = None
            for tmdb_id in ids:
                try:
                    details = tmdb.movie(tmdb_id)
                except ApiError as error:
                    stored = index.find_tmdb(tmdb_id)
                    if error.status == 404 and stored and not stored.plex_present:
                        stored.release_date = None  # Deleted on TMDb: it will not premiere.
                        session.commit()
                    else:
                        scan.fail(f"movie {tmdb_id}", error)
                    continue
                released = parse_date(details.get("release_date"))
                found = Movie(
                    tmdb_id=tmdb_id,
                    imdb_id=details.get("imdb_id") or None,
                    title=details["title"],
                    original_title=details.get("original_title"),
                    release_date=released,
                    year=released.year if released else None,
                    genres=",".join(g["name"] for g in details.get("genres", [])) or None,
                    rating=details.get("vote_average") or None,
                    vote_count=details.get("vote_count"),
                    runtime_minutes=details.get("runtime") or None,
                )
                row = index.find(found)
                if row is None:
                    session.add(found)
                    index.add(found)
                else:
                    # Fill in TMDb facts without overwriting what Plex says about its own copy.
                    row.tmdb_id = row.tmdb_id or found.tmdb_id
                    row.imdb_id = row.imdb_id or found.imdb_id
                    if row.plex_present:
                        row.release_date = row.release_date or found.release_date
                        row.year = row.year or found.year
                    else:
                        # TMDb is authoritative here, including a date that has been withdrawn.
                        row.release_date = found.release_date
                        row.year = found.year or row.year
                    row.vote_count = found.vote_count
                    row.genres = found.genres or row.genres
                    row.rating = found.rating or row.rating
                session.commit()
                scan.processed += 1
