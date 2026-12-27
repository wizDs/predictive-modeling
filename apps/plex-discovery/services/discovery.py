"""Turn the database into report findings: what is new, upcoming or missing from Plex."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from config.settings import Settings
from database.models import Movie, StreamingAvailability, StreamingCheck, TvShow
from database.repository import has_successful_scan

# Availability that costs nothing extra to watch.
WATCHABLE = ("sub", "free")
# An offer not confirmed for this long is no longer presented as current.
OFFER_MAX_AGE = timedelta(days=30)
# TMDb names some TV genres differently from the movie genres.
TV_GENRE_ALIASES = {
    "science fiction": "sci-fi & fantasy",
    "fantasy": "sci-fi & fantasy",
    "action": "action & adventure",
    "adventure": "action & adventure",
    "war": "war & politics",
}
TYPE_LABELS = {"sub": "stream", "free": "free", "rent": "rent", "buy": "buy", "tve": "TV login"}

SECTIONS = {
    "behind": "Your series with released episodes you don't have",
    "new_movies": "New movies",
    "new_episodes": "New episodes",
    "new_seasons": "New seasons",
    "new_series": "New series",
    "upcoming_movies": "Upcoming movies",
    "upcoming_seasons": "Upcoming seasons",
    "upcoming_episodes": "Upcoming episodes",
    "streaming_news": "Streaming news",
    "missing": "Missing in Plex",
}


@dataclass(frozen=True)
class Finding:
    section: str
    key: str  # Stable identity used to avoid reporting the same news twice.
    title: str
    when: date | None
    in_plex: bool
    providers: str = ""


@dataclass
class Report:
    findings: list[Finding]
    warnings: list[str]


Offers = dict[tuple[str, int], list[StreamingAvailability]]


def _providers(offers: list[StreamingAvailability]) -> str:
    by_provider: dict[str, list[str]] = {}
    for offer in sorted(offers, key=lambda o: o.availability_type != "sub"):
        label = TYPE_LABELS.get(offer.availability_type, offer.availability_type)
        by_provider.setdefault(offer.provider, []).append(label)
    return ", ".join(f"{name} ({'/'.join(labels)})" for name, labels in sorted(by_provider.items()))


def passes_filters(settings: Settings, genres: str | None, rating: float | None) -> bool:
    wanted = settings.genre_filter
    wanted |= {TV_GENRE_ALIASES[g] for g in wanted if g in TV_GENRE_ALIASES}
    if wanted and not wanted & {g.casefold() for g in (genres or "").split(",")}:
        return False
    return rating is None or rating >= settings.min_rating


def movie_wanted(settings: Settings, movie: Movie, today: date) -> bool:
    """The configured genre, rating and vote filters, for a movie with a release date."""
    released = movie.release_date is not None and movie.release_date <= today
    # Upcoming movies have no meaningful rating or votes yet.
    if released and movie.vote_count is not None and movie.vote_count < settings.min_votes:
        return False
    return passes_filters(settings, movie.genres, movie.rating if released else None)


def _label(title: str, year: int | None) -> str:
    return f"{title} ({year})" if year else title


def build_report(session: Session, settings: Settings, today: date) -> Report:
    cutoff = today - timedelta(days=settings.lookback_days)
    horizon = today + timedelta(days=settings.horizon_days)
    since = datetime.combine(cutoff, time.min)

    rows = list(
        session.scalars(
            select(StreamingAvailability).where(
                StreamingAvailability.country == settings.country.upper()
            )
        )
    )
    # An offer's age is that of the last lookup of its title.
    fresh = {
        (check.media_type, check.tmdb_id)
        for check in session.scalars(
            select(StreamingCheck).where(StreamingCheck.country == settings.country.upper())
        )
        if check.last_checked.date() >= today - OFFER_MAX_AGE
    }
    offers: Offers = {}
    for row in rows:
        if row.removed_at is None and (row.media_type, row.tmdb_id) in fresh:
            offers.setdefault((row.media_type, row.tmdb_id), []).append(row)

    findings: list[Finding] = []
    names: dict[tuple[str, int], tuple[str, bool]] = {}

    def offers_for(media_type: str, tmdb_id: int | None) -> list[StreamingAvailability]:
        return offers.get((media_type, tmdb_id), []) if tmdb_id else []

    def add(
        section: str,
        key: str,
        title: str,
        when: date | None,
        in_plex: bool,
        available: list[StreamingAvailability],
    ) -> None:
        findings.append(Finding(section, f"{section}:{key}", title, when, in_plex, _providers(available)))

    for movie in session.scalars(select(Movie)):
        name = _label(movie.title, movie.year)
        if movie.tmdb_id:
            names["movie", movie.tmdb_id] = (name, movie.plex_present)
        released = movie.release_date
        if movie.plex_present or released is None:
            continue
        if not movie_wanted(settings, movie, today):
            continue
        available = offers_for("movie", movie.tmdb_id)
        if cutoff <= released <= today:
            add("new_movies", str(movie.id), name, released, False, available)
        elif today < released <= horizon:
            add("upcoming_movies", f"{movie.id}:{released}", name, released, False, available)
        if released <= today and any(o.availability_type in WATCHABLE for o in available):
            add("missing", f"movie:{movie.id}", name, released, False, available)

    shows = session.scalars(
        select(TvShow).options(selectinload(TvShow.seasons), selectinload(TvShow.episodes))
    )
    for show in shows:
        name = _label(show.title, show.year)
        if show.tmdb_id:
            names["tv", show.tmdb_id] = (name, show.plex_present)
        available = offers_for("tv", show.tmdb_id)
        watchable = any(o.availability_type in WATCHABLE for o in available)
        if not show.plex_present:
            if not passes_filters(settings, show.genres, None):
                continue
            first = show.first_air_date
            if first and cutoff <= first <= today:
                add("new_series", str(show.id), name, first, False, available)
                if watchable:
                    add("missing", f"tv:{show.id}", name, first, False, available)
            elif first and today < first <= horizon:
                add("upcoming_seasons", f"{show.id}:1:{first}", f"{name}, season 1", first, False, available)
            continue

        owned_seasons = {e.season_number for e in show.episodes if e.plex_present}
        aired = [s.season_number for s in show.seasons if s.air_date and s.air_date <= today]
        for season in show.seasons:
            number, premiere = season.season_number, season.air_date
            title = f"{name}, season {number}"
            in_plex = number in owned_seasons
            if premiere and cutoff <= premiere <= today:
                add("new_seasons", f"{show.id}:{number}", title, premiere, in_plex, available)
            elif (premiere and premiere > today) or (
                premiere is None and not in_plex and number > max(aired, default=0)
            ):
                add("upcoming_seasons", f"{show.id}:{number}:{premiere}", title, premiere, in_plex, available)
        # Every released episode Plex lacks, however old: one row per series.
        behind = sorted(
            (e.season_number, e.episode_number, e.air_date)
            for e in show.episodes
            if not e.plex_present and e.season_number > 0 and e.air_date and e.air_date <= today
        )
        if behind:
            (first_s, first_e, _), (last_s, last_e, _) = behind[0], behind[-1]
            span = f"S{first_s:02}E{first_e:02}"
            if len(behind) > 1:
                span += f" to S{last_s:02}E{last_e:02}"
            noun = "episode" if len(behind) == 1 else "episodes"
            add(
                "behind",
                # Changes when another episode airs, so the series is highlighted again.
                f"{show.id}:{last_s}:{last_e}",
                f"{name}: {len(behind)} {noun}, {span}",
                max(aired_on for _, _, aired_on in behind),
                True,
                available,
            )
        for episode in show.episodes:
            airs = episode.air_date
            if episode.plex_present or episode.season_number == 0 or airs is None:
                continue
            title = f"{name} S{episode.season_number:02}E{episode.episode_number:02}"
            if episode.title:
                title = f"{title} - {episode.title}"
            # Not the row ID: SQLite can reuse it after an episode is deleted.
            key = f"{show.id}:{episode.season_number}:{episode.episode_number}"
            if cutoff <= airs <= today:
                add("new_episodes", key, title, airs, False, available)
                if watchable:
                    add("missing", f"episode:{key}", title, airs, False, available)
            elif today < airs <= horizon:
                add("upcoming_episodes", f"{key}:{airs}", title, airs, False, available)

    for row in rows:
        if row.availability_type not in WATCHABLE or (row.media_type, row.tmdb_id) not in names:
            continue
        name, in_plex = names[row.media_type, row.tmdb_id]
        key = f"{row.media_type}:{row.tmdb_id}:{row.provider}:{row.availability_type}"
        if row.removed_at is None and not row.baseline and row.first_seen >= since:
            add("streaming_news", f"{key}:added:{row.first_seen.date()}",
                f"{name}: now on {row.provider}", row.first_seen.date(), in_plex, [row])
        elif row.removed_at is not None and row.removed_at >= since:
            add("streaming_news", f"{key}:removed:{row.removed_at.date()}",
                f"{name}: left {row.provider}", row.removed_at.date(), in_plex, [])

    warnings = [
        f"No successful Plex {label} scan yet, so library comparisons are incomplete."
        for scan_type, label in (("plex_movies", "movie"), ("plex_tv", "TV"))
        if not has_successful_scan(session, scan_type)
    ]
    order = list(SECTIONS)
    def position(finding: Finding) -> tuple[int, int, str]:
        day = (finding.when or date.max).toordinal()
        # Soonest first, except that the series you are behind on read best newest first.
        return order.index(finding.section), -day if finding.section == "behind" else day, finding.title

    findings.sort(key=position)
    return Report(findings, warnings)
