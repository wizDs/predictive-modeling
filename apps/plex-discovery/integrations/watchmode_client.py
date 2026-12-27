"""Watchmode API v1, used for streaming availability when an API key is configured.

Costs are in monthly credits (free plan: 2,500, sources for up to 3 countries, cached data
must be refreshed or deleted within 30 days). Resolving a TMDb ID costs 1 credit, so the
Watchmode ID is cached and later lookups cost only the 1 credit for sources.
"""

from datetime import timedelta
from typing import Any

from integrations.http import ApiClient, ApiError

BASE_URL = "https://api.watchmode.com/v1"
ID_TTL = timedelta(days=30)
SOURCES_TTL = timedelta(hours=12)
MIN_INTERVAL = 0.5  # The free plan allows 120 requests per minute.


class WatchmodeClient:
    def __init__(self, api: ApiClient) -> None:
        self._api = api

    def status(self) -> dict[str, Any]:
        """Quota and usage for the current month. Costs no credits."""
        return self._api.get("/status/")

    def remaining_credits(self) -> int:
        status = self.status()
        return status["quota"] - status["quotaUsed"]

    def lookup_cost(self, media_type: str, tmdb_id: int) -> int:
        """Credits a sources() call will use at most: 1, plus 1 if the ID must be resolved."""
        cached = self._api.is_cached("/search/", self._id_params(media_type, tmdb_id), ID_TTL)
        return 1 if cached else 2

    def _id_params(self, media_type: str, tmdb_id: int) -> dict[str, Any]:
        return {"search_field": f"tmdb_{media_type}_id", "search_value": tmdb_id}

    def _watchmode_id(self, media_type: str, tmdb_id: int) -> int | None:
        params = self._id_params(media_type, tmdb_id)
        results = self._api.get("/search/", params, ID_TTL)["title_results"]
        return results[0]["id"] if results else None

    def sources(self, media_type: str, tmdb_id: int, country: str) -> list[tuple[str, str]]:
        watchmode_id = self._watchmode_id(media_type, tmdb_id)
        if watchmode_id is None:
            return []
        try:
            rows = self._api.get(f"/title/{watchmode_id}/sources/", {"regions": country}, SOURCES_TTL)
        except ApiError as error:
            if error.status == 404:
                return []
            raise
        return sorted({(r["name"], r["type"]) for r in rows if r.get("region") == country})
