"""TV: sync the Plex library, then check TMDb for new and announced seasons and episodes."""

from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.models import Episode, Season, TvShow
from database.repository import recorded_scan
from integrations.http import ApiError
from integrations.plex_client import PlexClient, PlexShow
from integrations.tmdb_client import TmdbClient, parse_date
from services.matching import MatchIndex


def sync_plex_shows(sessions: sessionmaker[Session], plex: PlexClient) -> None:
    with recorded_scan(sessions, "plex_tv") as scan:
        items = plex.shows()
        with sessions.begin() as session:
            apply_plex_shows(session, items)
        scan.processed = len(items)


def apply_plex_shows(session: Session, items: list[PlexShow]) -> None:
    rows = list(session.scalars(select(TvShow)))
    index = MatchIndex(rows)
    present: set[TvShow] = set()
    owned: dict[TvShow, set[tuple[int, int]]] = {}
    for item in items:
        fields = {k: v for k, v in vars(item).items() if k != "episodes"}
        candidate = TvShow(**fields, plex_present=True)
        row = index.find(candidate)
        if row is None:
            row = candidate
            session.add(row)
            index.add(row)
        else:
            for name, value in fields.items():
                if value is not None:
                    setattr(row, name, value)
            row.plex_present = True
        present.add(row)

        episodes = {(e.season_number, e.episode_number): e for e in row.episodes}
        for found in item.episodes:
            number = (found.season_number, found.episode_number)
            episode = episodes.get(number)
            if episode is None:
                episode = Episode(season_number=number[0], episode_number=number[1])
                row.episodes.append(episode)
                episodes[number] = episode
            episode.title = episode.title or found.title
            episode.air_date = episode.air_date or found.air_date
            episode.watched = found.watched
            episode.plex_present = True
            owned.setdefault(row, set()).add(number)

    for row in rows:
        if row not in present:
            row.plex_present = False
    # The same show can be in several libraries, so clear flags only after reading all of them.
    for row in rows:
        for episode in row.episodes:
            if (episode.season_number, episode.episode_number) not in owned.get(row, set()):
                episode.plex_present = False


def apply_show_details(row: TvShow, details: dict[str, Any]) -> None:
    first_aired = parse_date(details.get("first_air_date"))
    row.imdb_id = row.imdb_id or details.get("external_ids", {}).get("imdb_id") or None
    row.first_air_date = first_aired or row.first_air_date
    row.year = row.year or (first_aired.year if first_aired else None)
    row.genres = ",".join(g["name"] for g in details.get("genres", [])) or row.genres
    row.rating = details.get("vote_average") or row.rating
    row.status = details.get("status")

    listed = {data["season_number"] for data in details.get("seasons", [])}
    # Drop what TMDb no longer announces, keeping anything Plex actually has.
    for stale in [s for s in row.seasons if s.season_number not in listed]:
        row.seasons.remove(stale)
    for gone in [e for e in row.episodes if e.season_number not in listed and not e.plex_present]:
        row.episodes.remove(gone)

    seasons = {s.season_number: s for s in row.seasons}
    for data in details.get("seasons", []):
        number = data["season_number"]
        if number == 0:  # Specials are not seasons to follow.
            continue
        season = seasons.get(number)
        if season is None:
            season = Season(season_number=number)
            row.seasons.append(season)
        season.air_date = parse_date(data.get("air_date"))
        season.episode_count = data.get("episode_count")


def seasons_to_fetch(row: TvShow, details: dict[str, Any]) -> list[int]:
    """The latest season Plex has and everything after it; older gaps are not tracked."""
    numbers = sorted(s["season_number"] for s in details.get("seasons", []) if s["season_number"] > 0)
    owned = [e.season_number for e in row.episodes if e.plex_present and e.season_number > 0]
    if owned:
        start = max(owned)
    else:
        last = details.get("last_episode_to_air") or {}
        start = last.get("season_number") or (numbers[-1] if numbers else 1)
    return [n for n in numbers if n >= start]


def apply_season(row: TvShow, season: dict[str, Any]) -> None:
    episodes = {(e.season_number, e.episode_number): e for e in row.episodes}
    for data in season.get("episodes", []):
        number = (data["season_number"], data["episode_number"])
        episode = episodes.get(number)
        if episode is None:
            episode = Episode(season_number=number[0], episode_number=number[1])
            row.episodes.append(episode)
        episode.tmdb_id = data["id"]
        episode.title = data.get("name") or episode.title
        episode.air_date = parse_date(data.get("air_date"))

    # Episodes TMDb removed or renumbered would otherwise "air" on their old date.
    number = season["season_number"]
    listed = {data["episode_number"] for data in season.get("episodes", [])}
    for gone in [e for e in row.episodes if e.season_number == number and not e.plex_present]:
        if gone.episode_number not in listed:
            row.episodes.remove(gone)


def monitor_shows(sessions: sessionmaker[Session], tmdb: TmdbClient) -> None:
    """Refresh every show in Plex. Each show is committed on its own, so a rerun resumes."""
    with recorded_scan(sessions, "tv_monitoring") as scan:
        with sessions() as session:
            ids = list(session.scalars(select(TvShow.id).where(TvShow.plex_present)))
        for show_id in ids:
            with sessions() as session:
                row = session.get_one(TvShow, show_id)
                # Fetch everything before changing any row: a pending change would be flushed
                # and hold SQLite's write lock while the API cache writes on its own connection.
                try:
                    tmdb_id = row.tmdb_id or tmdb.find_show_id(row.imdb_id, row.title, row.year)
                    if tmdb_id is None:
                        scan.fail(row.title, LookupError("no TMDb match"))
                        continue
                    details = tmdb.show(tmdb_id)
                    seasons = [tmdb.season(tmdb_id, n) for n in seasons_to_fetch(row, details)]
                except ApiError as error:
                    scan.fail(row.title, error)
                    continue
                row.tmdb_id = tmdb_id
                apply_show_details(row, details)
                for season in seasons:
                    apply_season(row, season)
                session.commit()
                scan.processed += 1


def discover_shows(
    sessions: sessionmaker[Session], tmdb: TmdbClient, settings: Settings, today: date
) -> None:
    """Find series premiering recently or soon that are not in Plex."""
    with recorded_scan(sessions, "tv_discovery") as scan:
        results = tmdb.discover(
            "tv",
            today - timedelta(days=settings.lookback_days),
            today + timedelta(days=settings.horizon_days),
            settings.discover_pages,
        )
        ids = dict.fromkeys(result["id"] for result in results)
        with sessions() as session:
            index = MatchIndex(list(session.scalars(select(TvShow))))
            for tmdb_id in ids:
                try:
                    details = tmdb.show(tmdb_id)
                except ApiError as error:
                    scan.fail(f"show {tmdb_id}", error)
                    continue
                first_aired = parse_date(details.get("first_air_date"))
                found = TvShow(
                    tmdb_id=tmdb_id,
                    imdb_id=details.get("external_ids", {}).get("imdb_id") or None,
                    title=details["name"],
                    original_title=details.get("original_name"),
                    year=first_aired.year if first_aired else None,
                )
                row = index.find(found)
                if row is None:
                    row = found
                    session.add(row)
                    index.add(row)
                elif row.plex_present:
                    continue  # monitor_shows handles these.
                row.tmdb_id = row.tmdb_id or tmdb_id
                apply_show_details(row, details)
                session.commit()
                scan.processed += 1
