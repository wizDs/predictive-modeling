from datetime import UTC, date, datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    # Naive UTC throughout: SQLite drops timezone information on round-trip.
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Movie(Base):
    __tablename__ = "movies"

    id: Mapped[int] = mapped_column(primary_key=True)
    tmdb_id: Mapped[int | None] = mapped_column(index=True)
    imdb_id: Mapped[str | None] = mapped_column(index=True)
    title: Mapped[str]
    original_title: Mapped[str | None]
    release_date: Mapped[date | None]
    year: Mapped[int | None]
    genres: Mapped[str | None]
    rating: Mapped[float | None]
    vote_count: Mapped[int | None]
    runtime_minutes: Mapped[int | None]
    resolution: Mapped[str | None]
    watched: Mapped[bool] = mapped_column(default=False)
    plex_present: Mapped[bool] = mapped_column(default=False)
    first_seen: Mapped[datetime] = mapped_column(default=utcnow)
    last_updated: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class TvShow(Base):
    __tablename__ = "tv_shows"

    id: Mapped[int] = mapped_column(primary_key=True)
    tmdb_id: Mapped[int | None] = mapped_column(index=True)
    imdb_id: Mapped[str | None] = mapped_column(index=True)
    title: Mapped[str]
    original_title: Mapped[str | None]
    first_air_date: Mapped[date | None]
    year: Mapped[int | None]
    genres: Mapped[str | None]
    rating: Mapped[float | None]
    status: Mapped[str | None]
    watched: Mapped[bool] = mapped_column(default=False)
    plex_present: Mapped[bool] = mapped_column(default=False)
    first_seen: Mapped[datetime] = mapped_column(default=utcnow)
    last_updated: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    seasons: Mapped[list["Season"]] = relationship(back_populates="show", cascade="all, delete-orphan")
    episodes: Mapped[list["Episode"]] = relationship(back_populates="show", cascade="all, delete-orphan")


class Season(Base):
    """A season as announced by TMDb. air_date is None while no premiere date is known."""

    __tablename__ = "seasons"
    __table_args__ = (UniqueConstraint("show_id", "season_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    show_id: Mapped[int] = mapped_column(ForeignKey("tv_shows.id"))
    season_number: Mapped[int]
    air_date: Mapped[date | None]
    episode_count: Mapped[int | None]
    first_seen: Mapped[datetime] = mapped_column(default=utcnow)

    show: Mapped[TvShow] = relationship(back_populates="seasons")


class Episode(Base):
    __tablename__ = "episodes"
    __table_args__ = (UniqueConstraint("show_id", "season_number", "episode_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    tmdb_id: Mapped[int | None]
    show_id: Mapped[int] = mapped_column(ForeignKey("tv_shows.id"))
    season_number: Mapped[int]
    episode_number: Mapped[int]
    title: Mapped[str | None]
    air_date: Mapped[date | None]
    watched: Mapped[bool] = mapped_column(default=False)
    plex_present: Mapped[bool] = mapped_column(default=False)
    first_seen: Mapped[datetime] = mapped_column(default=utcnow)

    show: Mapped[TvShow] = relationship(back_populates="episodes")


class StreamingAvailability(Base):
    """One provider offering one title. Rows are closed with removed_at rather than deleted."""

    __tablename__ = "streaming_availability"

    id: Mapped[int] = mapped_column(primary_key=True)
    tmdb_id: Mapped[int] = mapped_column(index=True)
    media_type: Mapped[str]  # "movie" or "tv"
    provider: Mapped[str]
    country: Mapped[str]
    availability_type: Mapped[str]  # sub, free, rent, buy, tve
    # True when found on the first check of a title, so it is not known to be a new arrival.
    baseline: Mapped[bool]
    first_seen: Mapped[datetime] = mapped_column(default=utcnow)
    last_checked: Mapped[datetime] = mapped_column(default=utcnow)
    removed_at: Mapped[datetime | None]


class StreamingCheck(Base):
    """When a title was last looked up, including titles with no availability at all."""

    __tablename__ = "streaming_checks"

    tmdb_id: Mapped[int] = mapped_column(primary_key=True)
    media_type: Mapped[str] = mapped_column(primary_key=True)
    country: Mapped[str] = mapped_column(primary_key=True)
    source: Mapped[str]  # "watchmode" or "tmdb"
    last_checked: Mapped[datetime]


class ScanHistory(Base):
    __tablename__ = "scan_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    scan_type: Mapped[str]
    scan_started: Mapped[datetime] = mapped_column(default=utcnow)
    scan_completed: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(default="running")  # running, success, partial, failed
    records_processed: Mapped[int] = mapped_column(default=0)


class ReportedItem(Base):
    """What has already been delivered on a channel, so the same news is not sent twice."""

    __tablename__ = "reported_items"

    channel: Mapped[str] = mapped_column(primary_key=True)
    item_key: Mapped[str] = mapped_column(primary_key=True)
    reported_at: Mapped[datetime] = mapped_column(default=utcnow)


class ApiCache(Base):
    __tablename__ = "api_cache"

    key: Mapped[str] = mapped_column(primary_key=True)
    body: Mapped[str]
    fetched_at: Mapped[datetime]
