"""Duplicate detection: IMDb ID, then TMDb ID, then normalized title + year."""

import re
import unicodedata
from collections.abc import Mapping
from typing import Any, Protocol

from sqlalchemy.orm import Session


class Identifiable(Protocol):
    @property
    def imdb_id(self) -> str | None: ...
    @property
    def tmdb_id(self) -> int | None: ...
    @property
    def title(self) -> str: ...
    @property
    def original_title(self) -> str | None: ...
    @property
    def year(self) -> int | None: ...


def normalize_title(title: str) -> str:
    text = unicodedata.normalize("NFKD", title.casefold().replace("&", " and "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]|_", "", text).split())


def _title_keys(item: Identifiable) -> list[tuple[str, int]]:
    if item.year is None:
        return []  # A title alone is never enough to match.
    titles = (item.title, item.original_title)
    return [(n, item.year) for t in titles if t and (n := normalize_title(t))]


def _conflicting(a: Identifiable, b: Identifiable) -> bool:
    """Both sides carry the same kind of ID and the values differ."""
    return any(
        x is not None and y is not None and x != y
        for x, y in ((a.imdb_id, b.imdb_id), (a.tmdb_id, b.tmdb_id))
    )


class MatchIndex[T: Identifiable]:
    """Lookup over one media type (movie and TV IDs must not share an index)."""

    def __init__(self, items: list[T] | None = None) -> None:
        self._by_imdb: dict[str, T] = {}
        self._by_tmdb: dict[int, T] = {}
        self._by_title: dict[tuple[str, int], list[T]] = {}
        for item in items or []:
            self.add(item)

    def add(self, item: T) -> None:
        if item.imdb_id:
            self._by_imdb.setdefault(item.imdb_id, item)
        if item.tmdb_id:
            self._by_tmdb.setdefault(item.tmdb_id, item)
        for key in _title_keys(item):
            self._by_title.setdefault(key, []).append(item)

    def find_tmdb(self, tmdb_id: int) -> T | None:
        return self._by_tmdb.get(tmdb_id)

    def find(self, item: Identifiable) -> T | None:
        if item.imdb_id and (found := self._by_imdb.get(item.imdb_id)):
            return found
        if item.tmdb_id and (found := self._by_tmdb.get(item.tmdb_id)):
            return found
        for key in _title_keys(item):
            for candidate in self._by_title.get(key, []):
                if not _conflicting(item, candidate):
                    return candidate
        return None


def upsert_from_plex[T: Identifiable](
    session: Session, index: MatchIndex[T], candidate: T, fields: Mapping[str, Any]
) -> T:
    """Merge a Plex item into the row it matches, or add it; empty values never overwrite."""
    row = index.find(candidate)
    if row is None:
        session.add(candidate)
        index.add(candidate)
        return candidate
    for name, value in fields.items():
        if value is not None:
            setattr(row, name, value)
    setattr(row, "plex_present", True)
    return row
