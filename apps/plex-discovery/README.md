# Plex Discovery

Compares new movies, episodes, seasons and Danish streaming availability with your Plex
library, and tells you what is new since last time (issue #53).

## Setup

```bash
cd apps/plex-discovery
uv sync
cp .env.example .env   # then fill it in
uv run python main.py check
```

| Setting | Where to get it |
|---|---|
| `PLEX_URL` | Address of your server, e.g. `http://192.168.1.10:32400` |
| `PLEX_TOKEN` | [Finding an authentication token](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/) |
| `TMDB_API_TOKEN` | The *API Read Access Token* (not the v3 API key) at <https://www.themoviedb.org/settings/api> |
| `WATCHMODE_API_KEY` | Optional, <https://api.watchmode.com/requestApiKey/> |

All other settings, with their defaults, are listed in [`.env.example`](.env.example).

## Usage

```bash
uv run python main.py scan               # everything
uv run python main.py scan plex          # or one step: plex, movies, tv, streaming
uv run python main.py report             # write reports/report-<date>.html and .md
uv run python main.py report --notify    # ...and send what is new
uv run python main.py run                # scan, report and notify in one go
uv run python main.py schedule           # stay running: daily scan, weekly report
```

The report file lists everything currently relevant and highlights what was not in an earlier
report. Notifications (email, Telegram, Discord) contain only what that channel has not
received before; a failed delivery is retried next time.

`schedule` waits for the next scheduled time, so run `run` once first. To avoid keeping a
process alive, put `uv run python main.py scan` (daily) and `... report --notify` (weekly) in
Windows Task Scheduler or cron instead.

## How it works

```
Plex ──> scanners ──┐
TMDb ──> scanners ──┼──> SQLite ──> services/discovery ──> services/reporting ──> files, notifications
Watchmode / TMDb ───┘
```

- **Matching:** IMDb ID, then TMDb ID, then normalized title + year. Items whose IDs disagree
  are never merged on title.
- **TV:** for each show in Plex, the latest season you have and every later one are checked.
  Missing episodes in *older* seasons are not reported. Specials (season 0) are ignored.
- **Series you are behind on:** every series in Plex with released episodes you lack, one row
  each, however long ago they aired.
- **New / upcoming:** "new" means premiered within `LOOKBACK_DAYS`; "upcoming" means within
  `HORIZON_DAYS`. Announced seasons without a date are listed as upcoming.
- **Discovery:** the `DISCOVER_PAGES` most popular pages (20 titles each) from TMDb. Movie
  dates are TMDb's primary (worldwide) release date, not the Danish one.
- **Streaming news:** changes are only visible from the second check of a title onwards.
- **Resuming:** API responses are cached and results are committed per title, so rerunning
  after a failure continues where it left off. Each step is recorded in `scan_history`.

### Choices that differ from the issue's proposal

- **Streaming data has two sources.** Watchmode is used when a key is set; otherwise TMDb's
  watch-provider data (from JustWatch), which covers Denmark at no extra cost.
- **Extra tables:** `seasons` (announced seasons), `streaming_checks`, `reported_items` (no
  repeated news) and `api_cache`.
- **`uv`/`pyproject.toml`** replaces `requirements.txt`, matching the rest of this repository.
- **Not included:** IMDb's API (TMDb supplies the IMDb IDs), pandas (nothing needs it) and a
  FastAPI web UI (the HTML report is the local web page).

## API limits

Checked against the providers' documentation when this was written; verify before relying on it.

- **Watchmode free plan:** 2,500 credits/month, 120 requests/minute, sources for at most
  **3 countries** (make sure Denmark is one of them), non-commercial use with attribution, and
  cached data must be refreshed or deleted within 30 days. A new title costs 2 credits and a
  recheck 1. `STREAMING_MAX_TITLES` and `STREAMING_RECHECK_DAYS` control the spend; the scan
  stops when the quota is used up.
- **TMDb:** roughly 40 requests/second; `429` responses are retried. Attribution to TMDB, and
  to JustWatch for watch providers, is required and included in the reports.

## Development

```bash
uv sync --group dev
uv run python -m pytest -q
uv run mypy --explicit-package-bases .
```

The tests use a fake Plex library and mocked HTTP responses; no server or API key is needed.
