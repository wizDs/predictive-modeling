"""TMDb API v3, the primary source for movie and TV metadata."""

from collections.abc import Iterator
from datetime import date, timedelta
from typing import Any

from integrations.http import ApiClient, ApiError

BASE_URL = "https://api.themoviedb.org/3"
DISCOVER_TTL = timedelta(hours=6)
DETAILS_TTL = timedelta(hours=12)
LOOKUP_TTL = timedelta(days=30)
PROVIDER_TTL = timedelta(hours=12)

# TMDb watch-provider categories mapped onto the availability types Watchmode uses.
PROVIDER_TYPES = {"flatrate": "sub", "free": "free", "ads": "free", "rent": "rent", "buy": "buy"}


def parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def genre_names(details: dict[str, Any]) -> str | None:
    """Genres in the comma-separated form the database stores."""
    return ",".join(g["name"] for g in details.get("genres", [])) or None


class TmdbClient:
    def __init__(self, api: ApiClient) -> None:
        self._api = api

    def check(self) -> None:
        self._api.get("/authentication")

    def discover(
        self, media_type: str, start: date, end: date, pages: int, min_votes: int = 0
    ) -> Iterator[dict[str, Any]]:
        """Titles premiering between start and end, most popular first."""
        date_field = "primary_release_date" if media_type == "movie" else "first_air_date"
        params: dict[str, Any] = {
            f"{date_field}.gte": start.isoformat(),
            f"{date_field}.lte": end.isoformat(),
            "sort_by": "popularity.desc",
            "include_adult": "false",
        }
        if min_votes:
            params["vote_count.gte"] = min_votes
        for page in range(1, pages + 1):
            body = self._api.get(f"/discover/{media_type}", {**params, "page": page}, DISCOVER_TTL)
            yield from body["results"]
            if page >= body["total_pages"]:
                return

    def movie(self, tmdb_id: int) -> dict[str, Any]:
        return self._api.get(f"/movie/{tmdb_id}", ttl=DETAILS_TTL)

    def show(self, tmdb_id: int) -> dict[str, Any]:
        return self._api.get(f"/tv/{tmdb_id}", {"append_to_response": "external_ids"}, DETAILS_TTL)

    def season(self, tmdb_id: int, season_number: int) -> dict[str, Any]:
        return self._api.get(f"/tv/{tmdb_id}/season/{season_number}", ttl=DETAILS_TTL)

    def find_show_id(self, imdb_id: str | None, title: str, year: int | None) -> int | None:
        """Resolve a show Plex has no TMDb ID for. Title search needs an exact title and year."""
        if imdb_id:
            found = self._api.get(f"/find/{imdb_id}", {"external_source": "imdb_id"}, LOOKUP_TTL)
            if found["tv_results"]:
                return found["tv_results"][0]["id"]
        if year is None:
            return None
        params = {"query": title, "first_air_date_year": year}
        wanted = title.casefold()
        for result in self._api.get("/search/tv", params, LOOKUP_TTL)["results"]:
            names = {result.get("name", "").casefold(), result.get("original_name", "").casefold()}
            if wanted in names:
                return result["id"]
        return None

    def watch_providers(self, media_type: str, tmdb_id: int, country: str) -> list[tuple[str, str]]:
        """(provider, availability type) pairs. TMDb's provider data comes from JustWatch."""
        try:
            body = self._api.get(f"/{media_type}/{tmdb_id}/watch/providers", ttl=PROVIDER_TTL)
        except ApiError as error:
            if error.status == 404:
                return []
            raise
        region = body.get("results", {}).get(country, {})
        return sorted(
            {
                (entry["provider_name"], availability)
                for category, availability in PROVIDER_TYPES.items()
                for entry in region.get(category, [])
            }
        )
