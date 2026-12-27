from database.models import Movie
from services.matching import MatchIndex, normalize_title


def movie(title: str = "Dune", year: int | None = 2021, **ids: object) -> Movie:
    return Movie(title=title, year=year, **ids)


def test_ids_win_over_titles() -> None:
    by_imdb, by_tmdb = movie(imdb_id="tt1"), movie("Other", tmdb_id=5)
    index = MatchIndex([by_tmdb, by_imdb])
    assert index.find(movie("x", imdb_id="tt1", tmdb_id=5)) is by_imdb
    assert index.find(movie("x", tmdb_id=5)) is by_tmdb


def test_title_needs_the_year() -> None:
    index = MatchIndex([movie("Amélie: The Film", 2001)])
    assert index.find(movie("amelie - the film", 2001)) is not None
    assert index.find(movie("amelie the film", 2002)) is None
    assert index.find(movie("amelie the film", None)) is None


def test_different_ids_are_not_merged_by_title() -> None:
    index = MatchIndex([movie(tmdb_id=1)])
    assert index.find(movie(tmdb_id=2)) is None
    assert index.find(movie(imdb_id="tt9")) is not None


def test_normalize_title() -> None:
    assert normalize_title("Law & Order:  SVU") == "law and order svu"
