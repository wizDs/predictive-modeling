"""Command line entry point: `uv run python main.py --help`."""

import argparse
import logging
import sys
from collections.abc import Callable
from datetime import date
from functools import partial

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings
from database.connection import connect
from database.repository import ApiCacheStore
from integrations import tmdb_client, watchmode_client
from integrations.http import ApiClient
from integrations.plex_client import PlexClient
from notifications.discord import send_discord
from notifications.email import send_email
from notifications.telegram import send_telegram
from scanners.movie_scanner import discover_movies, sync_plex_movies
from scanners.streaming_scanner import scan_streaming
from scanners.tv_scanner import discover_shows, monitor_shows, sync_plex_shows
from services.discovery import build_report
from services.reporting import Sender, notify, write_report

log = logging.getLogger("plex_discovery")

SCANS = ("plex", "movies", "tv", "streaming")


class ConfigError(Exception):
    pass


def make_plex(settings: Settings) -> PlexClient:
    if not (settings.plex_url and settings.plex_token):
        raise ConfigError("Set PLEX_URL and PLEX_TOKEN")
    return PlexClient(settings.plex_url, settings.plex_token.get_secret_value())


def make_tmdb(settings: Settings, sessions: sessionmaker[Session]) -> tmdb_client.TmdbClient:
    if not settings.tmdb_api_token:
        raise ConfigError("Set TMDB_API_TOKEN")
    token = settings.tmdb_api_token.get_secret_value()
    api = ApiClient(
        "tmdb",
        tmdb_client.BASE_URL,
        {"Authorization": f"Bearer {token}"},
        ApiCacheStore(sessions),
        min_interval=0.05,
    )
    return tmdb_client.TmdbClient(api)


def make_watchmode(
    settings: Settings, sessions: sessionmaker[Session]
) -> watchmode_client.WatchmodeClient | None:
    if not settings.watchmode_api_key:
        return None
    api = ApiClient(
        "watchmode",
        watchmode_client.BASE_URL,
        {"X-API-Key": settings.watchmode_api_key.get_secret_value()},
        ApiCacheStore(sessions),
        min_interval=watchmode_client.MIN_INTERVAL,
    )
    return watchmode_client.WatchmodeClient(api)


def make_senders(settings: Settings) -> dict[str, Sender]:
    senders: dict[str, Sender] = {}
    if settings.smtp_host and settings.email_to:
        senders["email"] = partial(send_email, settings)
    if settings.telegram_bot_token and settings.telegram_chat_id:
        senders["telegram"] = partial(send_telegram, settings)
    if settings.discord_webhook_url:
        senders["discord"] = partial(send_discord, settings)
    return senders


def run_steps(steps: list[tuple[str, Callable[[], object]]]) -> bool:
    """Run every step even if an earlier one fails, e.g. while the Plex server is offline."""
    ok = True
    for name, step in steps:
        log.info("Starting %s", name)
        try:
            step()
        except ConfigError as error:
            log.error("%s: %s", name, error)
            ok = False
        except Exception:
            log.exception("%s failed", name)
            ok = False
    return ok


def scan(settings: Settings, sessions: sessionmaker[Session], which: tuple[str, ...]) -> bool:
    today = date.today()

    def tmdb() -> tmdb_client.TmdbClient:
        return make_tmdb(settings, sessions)

    # Discover queries are keyed by date, so old responses would otherwise pile up.
    ApiCacheStore(sessions).purge("tmdb:", tmdb_client.LOOKUP_TTL)

    steps: dict[str, list[tuple[str, Callable[[], object]]]] = {
        "plex": [
            ("Plex movies", lambda: sync_plex_movies(sessions, make_plex(settings))),
            ("Plex TV", lambda: sync_plex_shows(sessions, make_plex(settings))),
        ],
        "movies": [("movie discovery", lambda: discover_movies(sessions, tmdb(), settings, today))],
        "tv": [
            ("TV monitoring", lambda: monitor_shows(sessions, tmdb())),
            ("TV discovery", lambda: discover_shows(sessions, tmdb(), settings, today)),
        ],
        "streaming": [
            (
                "streaming availability",
                lambda: scan_streaming(
                    sessions, tmdb(), make_watchmode(settings, sessions), settings, today
                ),
            )
        ],
    }
    return run_steps([step for name in which for step in steps[name]])


def report(settings: Settings, sessions: sessionmaker[Session], send: bool) -> bool:
    today = date.today()
    with sessions() as session:
        result = build_report(session, settings, today)
    path = write_report(sessions, result, settings.report_dir, today)
    log.info("Report written to %s", path)
    if not send:
        return True
    senders = make_senders(settings)
    if not senders:
        log.warning("No notification channel is configured")
    return notify(sessions, result, senders, today)


def check(settings: Settings, sessions: sessionmaker[Session]) -> bool:
    """Test each integration on its own."""

    def plex() -> None:
        log.info("Plex OK: %s", make_plex(settings).server_name())

    def tmdb() -> None:
        make_tmdb(settings, sessions).check()
        log.info("TMDb OK")

    def watchmode() -> None:
        client = make_watchmode(settings, sessions)
        if client is None:
            log.info("Watchmode not configured; streaming data comes from TMDb/JustWatch")
            return
        status = client.status()
        log.info("Watchmode OK: %s of %s credits used", status["quotaUsed"], status["quota"])

    return run_steps([("Plex", plex), ("TMDb", tmdb), ("Watchmode", watchmode)])


def schedule(settings: Settings, sessions: sessionmaker[Session]) -> None:
    scheduler = BlockingScheduler(
        job_defaults={"coalesce": True, "misfire_grace_time": 6 * 3600, "max_instances": 1}
    )
    scheduler.add_job(
        scan, CronTrigger(hour=settings.daily_scan_hour), args=[settings, sessions, SCANS], id="scan"
    )
    scheduler.add_job(
        report,
        CronTrigger(day_of_week=settings.weekly_report_day, hour=settings.weekly_report_hour),
        args=[settings, sessions, True],
        id="report",
    )
    log.info("Scheduler running; press Ctrl+C to stop")
    scheduler.start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="test the Plex, TMDb and Watchmode connections")
    scan_parser = commands.add_parser("scan", help="update the local database")
    scan_parser.add_argument("what", nargs="?", choices=[*SCANS, "all"], default="all")
    report_parser = commands.add_parser("report", help="write the report")
    report_parser.add_argument("--notify", action="store_true", help="also send what is new")
    commands.add_parser("run", help="scan everything, write the report and notify")
    commands.add_parser("schedule", help="scan daily and report weekly until stopped")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs full request URLs at INFO, and Telegram and Discord URLs contain secrets.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    sessions = connect(settings.database_path)

    match args.command:
        case "check":
            ok = check(settings, sessions)
        case "scan":
            ok = scan(settings, sessions, SCANS if args.what == "all" else (args.what,))
        case "report":
            ok = report(settings, sessions, args.notify)
        case "run":
            scanned = scan(settings, sessions, SCANS)
            ok = report(settings, sessions, True) and scanned
        case _:
            schedule(settings, sessions)
            ok = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
