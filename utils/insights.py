"""Automatic insights generated from the cleaned movie dataset.

Every insight is returned as a small dictionary so it can be displayed in a
notebook now and in dashboard cards later.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from utils import eda
from utils.helpers import format_large_number, format_number, format_rating, format_runtime
from utils.logger import get_logger

logger = get_logger(__name__)


def highest_rated_genre(df: pd.DataFrame, min_movies: int = 5) -> dict[str, Any]:
    """Genre with the best average rating (needs ``min_movies`` movies)."""
    return eda.top_rated_genre(df, min_movies)


def most_popular_genre(df: pd.DataFrame) -> dict[str, Any]:
    """Genre that collected the most votes in total."""
    summary = eda.genre_summary(df)
    if summary.empty:
        raise eda.EDAError("No valid genres found in the dataset.")
    top = summary.sort_values("total_votes", ascending=False).iloc[0]
    return {
        "genre": str(top["genre"]),
        "total_votes": int(top["total_votes"]),
        "movie_count": int(top["movie_count"]),
    }


def average_movie_rating(df: pd.DataFrame) -> dict[str, Any]:
    """Average rating and its spread."""
    stats = eda.rating_statistics(df)
    return {"average_rating": round(stats["mean"], 2), "median": stats["median"], "std": stats["std"]}


def most_common_certificate(df: pd.DataFrame) -> dict[str, Any]:
    """Most frequent certificate, ignoring unknown values."""
    dist = eda.certificate_distribution(df)
    known = dist[dist["certificate"] != eda.UNKNOWN_LABEL]
    if known.empty:
        raise eda.EDAError("No known certificates in the dataset.")
    top = known.iloc[0]
    return {
        "certificate": str(top["certificate"]),
        "movie_count": int(top["movie_count"]),
        "percentage": float(top["percentage"]),
    }


def top_director(df: pd.DataFrame) -> dict[str, Any]:
    """Director with the most movies."""
    top = eda.top_directors(df, n=1, min_movies=1)
    if top.empty:
        raise eda.EDAError("No known directors in the dataset.")
    row = top.iloc[0]
    return {
        "director": str(row["director"]),
        "movie_count": int(row["movie_count"]),
        "avg_rating": float(row["avg_rating"]),
    }


def most_voted_movie(df: pd.DataFrame) -> dict[str, Any]:
    """Movie with the highest number of votes."""
    eda.validate_eda_input(df)
    return eda.movie_record(df.sort_values("votes", ascending=False).iloc[0])


def average_runtime(df: pd.DataFrame) -> dict[str, Any]:
    """Average runtime in minutes."""
    stats = eda.runtime_statistics(df)
    return {
        "average_minutes": round(stats["mean"], 1),
        "median_minutes": stats["median"],
        "movies_with_runtime": stats["count"],
    }


def movies_released_per_decade(df: pd.DataFrame) -> dict[str, Any]:
    """Number of movies per decade and the busiest decade."""
    per_decade = eda.movies_per_decade(df)
    busiest = per_decade.sort_values("movie_count", ascending=False).iloc[0]
    return {
        "counts": {int(d): int(c) for d, c in zip(per_decade["decade"], per_decade["movie_count"])},
        "busiest_decade": int(busiest["decade"]),
        "busiest_decade_count": int(busiest["movie_count"]),
    }


_INSIGHT_FUNCTIONS: dict[str, Callable[[pd.DataFrame], dict[str, Any]]] = {
    "highest_rated_genre": highest_rated_genre,
    "most_popular_genre": most_popular_genre,
    "average_movie_rating": average_movie_rating,
    "most_common_certificate": most_common_certificate,
    "oldest_movie": eda.oldest_movie,
    "newest_movie": eda.newest_movie,
    "top_director": top_director,
    "most_voted_movie": most_voted_movie,
    "average_runtime": average_runtime,
    "movies_per_decade": movies_released_per_decade,
}


def generate_insights(df: pd.DataFrame) -> dict[str, dict[str, Any] | None]:
    """Generate every insight.

    Insights that cannot be computed (for example when the dataset has no
    director column) are returned as ``None`` instead of raising an error.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Dictionary mapping insight names to their result dictionaries.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        EDAError: If ``df`` is empty or lacks the core columns.
    """
    eda.validate_eda_input(df)
    results: dict[str, dict[str, Any] | None] = {}
    for name, func in _INSIGHT_FUNCTIONS.items():
        try:
            results[name] = func(df)
        except eda.EDAError as error:
            logger.info("Insight '%s' skipped: %s", name, error)
            results[name] = None
    return results


def insights_to_sentences(insights: dict[str, dict[str, Any] | None]) -> list[str]:
    """Turn the insights dictionary into readable sentences."""
    s: list[str] = []
    if i := insights.get("highest_rated_genre"):
        s.append(
            f"Highest rated genre: {i['genre']} (average {format_rating(i['avg_rating'])} "
            f"across {i['movie_count']} movies)."
        )
    if i := insights.get("most_popular_genre"):
        s.append(f"Most popular genre by votes: {i['genre']} ({format_large_number(i['total_votes'])} votes).")
    if i := insights.get("average_movie_rating"):
        s.append(f"Average movie rating: {format_rating(i['average_rating'])}.")
    if i := insights.get("most_common_certificate"):
        s.append(f"Most common certificate: {i['certificate']} ({i['percentage']}% of movies).")
    if i := insights.get("oldest_movie"):
        s.append(f"Oldest movie: {i['title']} ({i['release_year']}).")
    if i := insights.get("newest_movie"):
        s.append(f"Newest movie: {i['title']} ({i['release_year']}).")
    if i := insights.get("top_director"):
        s.append(f"Top director: {i['director']} with {i['movie_count']} movies.")
    if i := insights.get("most_voted_movie"):
        s.append(f"Most voted movie: {i['title']} ({format_number(i['votes'])} votes).")
    if i := insights.get("average_runtime"):
        s.append(f"Average runtime: {format_runtime(i['average_minutes'])}.")
    if i := insights.get("movies_per_decade"):
        s.append(f"Busiest decade: the {i['busiest_decade']}s with {i['busiest_decade_count']} movies.")
    return s
