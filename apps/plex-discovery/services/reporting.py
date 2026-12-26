"""Render a report as Markdown, HTML and plain notification text, and deliver what is new."""

import html
import logging
from collections.abc import Callable, Iterator, Mapping
from datetime import date
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from database.repository import mark_reported, reported_keys
from services.discovery import SECTIONS, Finding, Report

log = logging.getLogger(__name__)

# (subject, plain text, HTML) -> None, raising on failure.
Sender = Callable[[str, str, str], None]

FILE_CHANNEL = "file"
ATTRIBUTION = (
    "Metadata from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB. "
    "Streaming availability from Watchmode, or from JustWatch via TMDB."
)


def _row(finding: Finding) -> tuple[str, str, str, str]:
    return (
        finding.title,
        finding.when.isoformat() if finding.when else "date unknown",
        finding.providers or "-",
        "yes" if finding.in_plex else "no",
    )


def _by_section(findings: list[Finding]) -> Iterator[tuple[str, list[Finding]]]:
    for section, heading in SECTIONS.items():
        yield heading, [f for f in findings if f.section == section]


def render_markdown(report: Report, new_keys: set[str], today: date) -> str:
    lines = [f"# Plex discovery report {today}", ""]
    lines += [f"> {w}" for w in report.warnings]
    for heading, items in _by_section(report.findings):
        lines += ["", f"## {heading} ({len(items)})", ""]
        if not items:
            lines.append("Nothing.")
            continue
        lines += ["| New | Title | Date | Where | In Plex |", "|---|---|---|---|---|"]
        for finding in items:
            cells = ["*" if finding.key in new_keys else "", *_row(finding)]
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join([*lines, "", ATTRIBUTION, ""])


def render_html(report: Report, new_keys: set[str], today: date) -> str:
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Plex discovery report</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:.3rem .6rem;text-align:left}"
        "tr.new{font-weight:600;background:#fff6cc;color:#000}</style>",
        f"<h1>Plex discovery report {today}</h1>",
    ]
    parts += [f"<p><em>{html.escape(w)}</em></p>" for w in report.warnings]
    for heading, items in _by_section(report.findings):
        parts.append(f"<h2>{heading} ({len(items)})</h2>")
        if not items:
            parts.append("<p>Nothing.</p>")
            continue
        parts.append("<table><tr><th>Title</th><th>Date</th><th>Where</th><th>In Plex</th></tr>")
        for finding in items:
            cells = "".join(f"<td>{html.escape(c)}</td>" for c in _row(finding))
            marker = " class='new'" if finding.key in new_keys else ""
            parts.append(f"<tr{marker}>{cells}</tr>")
        parts.append("</table>")
    parts.append(f"<p><small>{ATTRIBUTION}</small></p>")
    return "\n".join(parts)


def render_text(findings: list[Finding]) -> str:
    lines: list[str] = []
    for heading, items in _by_section(findings):
        if not items:
            continue
        lines += ["", heading]
        for finding in items:
            title, when, providers, _ = _row(finding)
            lines.append(f"- {title} ({when})" + (f": {providers}" if finding.providers else ""))
    return "\n".join([*lines, "", ATTRIBUTION]).strip()


def _unreported(sessions: sessionmaker[Session], report: Report, channel: str) -> list[Finding]:
    with sessions() as session:
        seen = reported_keys(session, channel)
    return [f for f in report.findings if f.key not in seen]


def _mark(sessions: sessionmaker[Session], channel: str, findings: list[Finding]) -> None:
    with sessions.begin() as session:
        mark_reported(session, channel, (f.key for f in findings))


def write_report(
    sessions: sessionmaker[Session], report: Report, directory: Path, today: date
) -> Path:
    """Write the full report; rows not in an earlier report file are highlighted."""
    fresh = _unreported(sessions, report, FILE_CHANNEL)
    keys = {f.key for f in fresh}
    directory.mkdir(parents=True, exist_ok=True)
    # A rerun on the same day gets its own file, so earlier highlights are not overwritten.
    stem, n = f"report-{today}", 2
    while (directory / f"{stem}.html").exists():
        stem, n = f"report-{today}-{n}", n + 1
    (directory / f"{stem}.md").write_text(render_markdown(report, keys, today), encoding="utf-8")
    path = directory / f"{stem}.html"
    path.write_text(render_html(report, keys, today), encoding="utf-8")
    _mark(sessions, FILE_CHANNEL, fresh)
    return path


def notify(
    sessions: sessionmaker[Session], report: Report, senders: Mapping[str, Sender], today: date
) -> bool:
    """Send each channel only what it has not received. Returns False if any channel failed."""
    ok = True
    for channel, send in senders.items():
        fresh = _unreported(sessions, report, channel)
        if not fresh:
            log.info("Nothing new for %s", channel)
            continue
        keys = {f.key for f in fresh}
        only_new = Report(fresh, report.warnings)
        try:
            send(
                f"Plex discovery: {len(fresh)} new items ({today})",
                render_text(fresh),
                render_html(only_new, keys, today),
            )
        except Exception as error:  # One broken channel must not block the others.
            log.error("Notification via %s failed: %s", channel, error)
            ok = False
            continue
        _mark(sessions, channel, fresh)
    return ok
