from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All configuration, read from environment variables or apps/plex-discovery/.env."""

    model_config = SettingsConfigDict(env_file=APP_DIR / ".env", extra="ignore", env_ignore_empty=True)

    plex_url: str | None = None
    plex_token: SecretStr | None = None
    tmdb_api_token: SecretStr | None = None
    watchmode_api_key: SecretStr | None = None

    database_path: Path = APP_DIR / "data" / "plex_discovery.db"
    report_dir: Path = APP_DIR / "reports"

    country: str = "DK"
    lookback_days: int = 45
    horizon_days: int = 180
    discover_pages: int = 5
    min_rating: float = 0.0
    min_votes: int = 0
    # Comma-separated TMDb genre names, e.g. "Drama,Science Fiction". Empty means all genres.
    genres: str = ""
    streaming_recheck_days: int = 3
    streaming_max_titles: int = 40

    daily_scan_hour: int = 6
    weekly_report_day: str = "sun"
    weekly_report_hour: int = 9

    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: SecretStr | None = None
    email_from: str | None = None
    email_to: str | None = None
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: SecretStr | None = None

    @property
    def genre_filter(self) -> set[str]:
        return {g.strip().casefold() for g in self.genres.split(",") if g.strip()}
