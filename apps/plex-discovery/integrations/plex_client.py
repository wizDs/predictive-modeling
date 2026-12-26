"""Read the Plex library into plain records, independent of plexapi objects."""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from plexapi.server import PlexServer


@dataclass
class PlexEpisode:
    season_number: int
    episode_number: int
    title: str | None
    air_date: date | None
    watched: bool


@dataclass
class PlexMovie:
    title: str
    original_title: str | None
    year: int | None
    imdb_id: str | None
    tmdb_id: int | None
    release_date: date | None
    genres: str | None
    rating: float | None
    runtime_minutes: int | None
    resolution: str | None
    watched: bool


@dataclass
class PlexShow:
    title: str
    original_title: str | None
    year: int | None
    imdb_id: str | None
    tmdb_id: int | None
    first_air_date: date | None
    genres: str | None
    rating: float | None
    watched: bool
    episodes: list[PlexEpisode] = field(default_factory=list)


def parse_guids(guids: list[str]) -> tuple[str | None, int | None]:
    """Extract (imdb_id, tmdb_id) from new-style and legacy-agent Plex GUIDs."""
    imdb_id: str | None = None
    tmdb_id: int | None = None
    for guid in guids:
        if match := re.search(r"imdb://(tt\d+)", guid):
            imdb_id = imdb_id or match[1]
        elif match := re.search(r"(?:tmdb|themoviedb)://(\d+)(?:\?|$)", guid):
            tmdb_id = tmdb_id or int(match[1])
    return imdb_id, tmdb_id


def _loaded(item: Any) -> Any:
    # plexapi otherwise re-fetches the whole item whenever an attribute is empty, which turns
    # one listing request into one request per library item.
    item._autoReload = False
    return item


def _ids(item: Any) -> tuple[str | None, int | None]:
    return parse_guids([g.id for g in item.guids] + [item.guid or ""])


def _date(value: Any) -> date | None:
    return value.date() if value else None


def _genres(item: Any) -> str | None:
    return ",".join(g.tag for g in item.genres) or None


def _rating(item: Any) -> float | None:
    return item.audienceRating or item.rating


class PlexClient:
    def __init__(self, url: str, token: str) -> None:
        self._server = PlexServer(url, token, timeout=60)

    def server_name(self) -> str:
        return str(self._server.friendlyName)

    def _sections(self, section_type: str) -> list[Any]:
        return [s for s in self._server.library.sections() if s.type == section_type]

    def movies(self) -> list[PlexMovie]:
        movies = []
        for section in self._sections("movie"):
            for item in map(_loaded, section.all()):
                imdb_id, tmdb_id = _ids(item)
                media = item.media
                movies.append(
                    PlexMovie(
                        title=item.title,
                        original_title=item.originalTitle,
                        year=item.year,
                        imdb_id=imdb_id,
                        tmdb_id=tmdb_id,
                        release_date=_date(item.originallyAvailableAt),
                        genres=_genres(item),
                        rating=_rating(item),
                        runtime_minutes=item.duration // 60_000 if item.duration else None,
                        resolution=media[0].videoResolution if media else None,
                        watched=bool(item.viewCount),
                    )
                )
        return movies

    def shows(self) -> list[PlexShow]:
        shows: list[PlexShow] = []
        for section in self._sections("show"):
            by_key: dict[int, PlexShow] = {}
            for item in map(_loaded, section.all()):
                imdb_id, tmdb_id = _ids(item)
                by_key[item.ratingKey] = PlexShow(
                    title=item.title,
                    original_title=item.originalTitle,
                    year=item.year,
                    imdb_id=imdb_id,
                    tmdb_id=tmdb_id,
                    first_air_date=_date(item.originallyAvailableAt),
                    genres=_genres(item),
                    rating=_rating(item),
                    watched=bool(item.leafCount) and item.viewedLeafCount == item.leafCount,
                )
            # One listing for all episodes in the section instead of one request per show.
            for item in map(_loaded, section.searchEpisodes()):
                show = by_key.get(item.grandparentRatingKey)
                if show is None or item.parentIndex is None or item.index is None:
                    continue
                show.episodes.append(
                    PlexEpisode(
                        season_number=item.parentIndex,
                        episode_number=item.index,
                        title=item.title,
                        air_date=_date(item.originallyAvailableAt),
                        watched=bool(item.viewCount),
                    )
                )
            shows.extend(by_key.values())
        return shows
