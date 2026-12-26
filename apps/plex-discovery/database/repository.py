import json
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from database.models import ApiCache, ReportedItem, ScanHistory, utcnow

log = logging.getLogger(__name__)


class ApiCacheStore:
    """Persistent response cache, so repeated and resumed scans do not repeat API calls."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get(self, key: str, ttl: timedelta) -> Any | None:
        with self._sessions() as session:
            row = session.get(ApiCache, key)
            if row is None or utcnow() - row.fetched_at > ttl:
                return None
            return json.loads(row.body)

    def put(self, key: str, value: Any) -> None:
        with self._sessions.begin() as session:
            session.merge(ApiCache(key=key, body=json.dumps(value), fetched_at=utcnow()))

    def purge(self, prefix: str, older_than: timedelta) -> None:
        with self._sessions.begin() as session:
            session.execute(
                delete(ApiCache).where(
                    ApiCache.key.startswith(prefix, autoescape=True),
                    ApiCache.fetched_at < utcnow() - older_than,
                )
            )


class ScanRecord:
    def __init__(self) -> None:
        self.processed = 0
        self.failed = 0

    def fail(self, what: str, error: Exception) -> None:
        self.failed += 1
        log.warning("Skipping %s: %s", what, error)


@contextmanager
def recorded_scan(sessions: sessionmaker[Session], scan_type: str) -> Iterator[ScanRecord]:
    """Write a scan_history row around a scan, also when the scan raises."""
    with sessions.begin() as session:
        history = ScanHistory(scan_type=scan_type)
        session.add(history)
    record = ScanRecord()
    status = "failed"
    try:
        yield record
        status = "partial" if record.failed else "success"
    finally:
        with sessions.begin() as session:
            row = session.get_one(ScanHistory, history.id)
            row.status = status
            row.records_processed = record.processed
            row.scan_completed = utcnow()


def has_successful_scan(session: Session, scan_type: str) -> bool:
    query = select(ScanHistory.id).where(
        ScanHistory.scan_type == scan_type, ScanHistory.status.in_(["success", "partial"])
    )
    return session.scalars(query.limit(1)).first() is not None


def reported_keys(session: Session, channel: str) -> set[str]:
    return set(session.scalars(select(ReportedItem.item_key).where(ReportedItem.channel == channel)))


def mark_reported(session: Session, channel: str, keys: Iterable[str]) -> None:
    for key in set(keys):
        session.merge(ReportedItem(channel=channel, item_key=key))
