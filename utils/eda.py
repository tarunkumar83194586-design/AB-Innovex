"""Exploratory Data Analysis (EDA) functions for the cleaned movie dataset.

Every function expects the DataFrame returned by
:func:`utils.preprocessing.clean_dataset` and returns plain Python objects or
pandas structures, so the results can be reused by notebooks and, later, by
the dashboard.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from utils.helpers import safe_percentage
from utils.logger import get_logger

logger = get_logger(__name__)

CORE_COLUMNS: tuple[str, ...] = ("title", "genre", "rating", "votes", "release_year")
UNKNOWN_LABEL = "Unknown"
PERCENTILES: tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95, 99)


# --------------------------------------------------------------------------- #
# Exceptions and validation
# --------------------------------------------------------------------------- #
class EDAError(Exception):
    """Raised when an analysis cannot be performed on the given data."""


class ColumnNotAvailableError(EDAError):
    """Raised when a column needed for an analysis is missing or empty."""


def validate_eda_input(df: pd.DataFrame, required: Sequence[str] = CORE_COLUMNS) -> None:
    """Validate a DataFrame before analysis.

    Args:
        df: DataFrame to check.
        required: Column names that must exist and contain data.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        EDAError: If the DataFrame is empty.
        ColumnNotAvailableError: If a required column is missing or entirely empty.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise EDAError("The dataset is empty; there is nothing to analyse.")
    missing = [col for col in required if col not in df.columns or df[col].isna().all()]
    if missing:
        raise ColumnNotAvailableError(f"Column(s) not available for this analysis: {', '.join(missing)}.")


def has_column(df: pd.DataFrame, column: str) -> bool:
    """Return True if ``column`` exists and has at least one non-missing value."""
    return column in df.columns and bool(df[column].notna().any())


def _check_positive_int(value: int, name: str) -> None:
    """Raise ValueError unless ``value`` is a positive integer."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"'{name}' must be a positive integer, got {value!r}.")


def explode_genres(df: pd.DataFrame, exclude_unknown: bool = True) -> pd.DataFrame:
    """Return one row per movie-genre pair (movies with several genres repeat).

    Args:
        df: Cleaned DataFrame with a ``genre`` column.
        exclude_unknown: Drop rows whose genre is ``"Unknown"``.

    Returns:
        DataFrame with a single genre per row.
    """
    validate_eda_input(df, ("genre",))
    exploded = df.assign(genre=df["genre"].astype(str).str.split(",")).explode("genre")
    exploded["genre"] = exploded["genre"].str.strip()
    exploded = exploded[exploded["genre"] != ""]
    if exclude_unknown:
        exploded = exploded[exploded["genre"] != UNKNOWN_LABEL]
    return exploded.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Dataset overview
# --------------------------------------------------------------------------- #
def dataset_shape(df: pd.DataFrame) -> tuple[int, int]:
    """Return ``(rows, columns)``."""
    validate_eda_input(df, ())
    return int(df.shape[0]), int(df.shape[1])


def column_list(df: pd.DataFrame) -> list[str]:
    """Return the list of column names."""
    validate_eda_input(df, ())
    return [str(col) for col in df.columns]


def data_types(df: pd.DataFrame) -> dict[str, str]:
    """Return ``{column: dtype}`` as strings."""
    validate_eda_input(df, ())
    return {str(col): str(dtype) for col, dtype in df.dtypes.items()}


def memory_usage_mb(df: pd.DataFrame) -> float:
    """Return the deep memory usage of the DataFrame in megabytes."""
    validate_eda_input(df, ())
    return round(float(df.memory_usage(deep=True).sum()) / (1024**2), 3)


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value counts and percentages for every column.

    Returns:
        DataFrame indexed by column with ``missing_count`` and
        ``missing_percent``, sorted from most to least missing.
    """
    validate_eda_input(df, ())
    counts = df.isna().sum()
    result = pd.DataFrame(
        {
            "missing_count": counts.astype(int),
            "missing_percent": [safe_percentage(c, len(df), 2) for c in counts],
        }
    )
    return result.sort_values("missing_count", ascending=False)


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for all numeric columns.

    Raises:
        EDAError: If the dataset has no numeric columns.
    """
    validate_eda_input(df, ())
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] == 0:
        raise EDAError("The dataset has no numeric columns to summarise.")
    return numeric.astype(float).describe(percentiles=[0.25, 0.5, 0.75]).round(2).T


def unique_genres(df: pd.DataFrame, exclude_unknown: bool = True) -> list[str]:
    """Return the sorted list of unique individual genres."""
    return sorted(explode_genres(df, exclude_unknown)["genre"].unique().tolist())


# --------------------------------------------------------------------------- #
# NumPy statistics
# --------------------------------------------------------------------------- #
def numpy_statistics(values: pd.Series | np.ndarray | Sequence[float]) -> dict[str, Any]:
    """Compute descriptive statistics with NumPy.

    Standard deviation and variance use the sample formula (``ddof=1``).

    Args:
        values: Numeric values; missing values are ignored.

    Returns:
        Dictionary with count, mean, median, std, variance, min, max, range,
        quartiles (q1, q2, q3), iqr and a ``percentiles`` sub-dictionary.

    Raises:
        EDAError: If there are no numeric values.
    """
    array = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if array.size == 0:
        raise EDAError("No numeric values available to compute statistics.")

    ddof = 1 if array.size > 1 else 0
    q1, q2, q3 = np.percentile(array, [25, 50, 75])
    return {
        "count": int(array.size),
        "mean": round(float(np.mean(array)), 4),
        "median": round(float(np.median(array)), 4),
        "std": round(float(np.std(array, ddof=ddof)), 4),
        "variance": round(float(np.var(array, ddof=ddof)), 4),
        "min": round(float(np.min(array)), 4),
        "max": round(float(np.max(array)), 4),
        "range": round(float(np.ptp(array)), 4),
        "q1": round(float(q1), 4),
        "q2": round(float(q2), 4),
        "q3": round(float(q3), 4),
        "iqr": round(float(q3 - q1), 4),
        "percentiles": {f"p{p}": round(float(v), 4) for p, v in zip(PERCENTILES, np.percentile(array, PERCENTILES))},
    }


def rating_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """NumPy statistics for the ``rating`` column."""
    validate_eda_input(df, ("rating",))
    return numpy_statistics(df["rating"])


def votes_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """NumPy statistics for the ``votes`` column."""
    validate_eda_input(df, ("votes",))
    return numpy_statistics(df["votes"])


def runtime_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """NumPy statistics for the ``runtime`` column (minutes).

    Raises:
        ColumnNotAvailableError: If the dataset has no runtime data.
    """
    validate_eda_input(df, ("runtime",))
    return numpy_statistics(df["runtime"])


# --------------------------------------------------------------------------- #
# Ratings
# --------------------------------------------------------------------------- #
def average_rating(df: pd.DataFrame) -> float:
    """Return the mean movie rating (rounded to 2 decimals)."""
    validate_eda_input(df, ("rating",))
    return round(float(np.mean(df["rating"].to_numpy(dtype=float))), 2)


def movie_record(row: pd.Series) -> dict[str, Any]:
    """Convert a DataFrame row to a small movie dictionary."""
    return {
        "title": str(row["title"]),
        "release_year": int(row["release_year"]),
        "genre": str(row["genre"]),
        "rating": float(row["rating"]),
        "votes": int(row["votes"]),
    }


def highest_rating(df: pd.DataFrame) -> dict[str, Any]:
    """Return the top-rated movie (ties broken by votes)."""
    validate_eda_input(df)
    row = df.sort_values(["rating", "votes"], ascending=[False, False]).iloc[0]
    return movie_record(row)


def lowest_rating(df: pd.DataFrame) -> dict[str, Any]:
    """Return the lowest-rated movie (ties broken by votes)."""
    validate_eda_input(df)
    row = df.sort_values(["rating", "votes"], ascending=[True, False]).iloc[0]
    return movie_record(row)


def average_votes(df: pd.DataFrame) -> float:
    """Return the mean number of votes per movie."""
    validate_eda_input(df, ("votes",))
    return round(float(np.mean(df["votes"].to_numpy(dtype=float))), 2)


def top_rated_movies(df: pd.DataFrame, n: int = 10, min_votes: int = 1000) -> pd.DataFrame:
    """Return the highest-rated movies with at least ``min_votes`` votes.

    Args:
        df: Cleaned DataFrame.
        n: Number of movies to return.
        min_votes: Minimum votes, which keeps rarely-rated films out of the list.

    Returns:
        DataFrame with title, release_year, genre, rating and votes.
    """
    validate_eda_input(df)
    _check_positive_int(n, "n")
    if min_votes < 0:
        raise ValueError("'min_votes' cannot be negative.")
    eligible = df[df["votes"] >= min_votes]
    columns = ["title", "release_year", "genre", "rating", "votes"]
    return eligible.sort_values(["rating", "votes"], ascending=[False, False]).head(n)[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Genres
# --------------------------------------------------------------------------- #
def movies_per_genre(df: pd.DataFrame, exclude_unknown: bool = True) -> pd.DataFrame:
    """Count movies per genre.

    Returns:
        DataFrame with ``genre`` and ``movie_count``, most common first.
    """
    counts = explode_genres(df, exclude_unknown)["genre"].value_counts()
    result = counts.rename_axis("genre").reset_index(name="movie_count")
    result["movie_count"] = result["movie_count"].astype(int)
    return result


def genre_summary(df: pd.DataFrame, min_movies: int = 1, exclude_unknown: bool = True) -> pd.DataFrame:
    """Summarise every genre.

    Args:
        df: Cleaned DataFrame.
        min_movies: Ignore genres with fewer movies than this.
        exclude_unknown: Drop the ``"Unknown"`` genre.

    Returns:
        DataFrame with ``genre``, ``movie_count``, ``avg_rating``, ``avg_votes``
        and ``total_votes``, sorted by average rating.
    """
    _check_positive_int(min_movies, "min_movies")
    validate_eda_input(df)
    exploded = explode_genres(df, exclude_unknown)
    summary = exploded.groupby("genre").agg(
        movie_count=("title", "size"),
        avg_rating=("rating", "mean"),
        avg_votes=("votes", "mean"),
        total_votes=("votes", "sum"),
    )
    summary = summary[summary["movie_count"] >= min_movies]
    summary[["avg_rating", "avg_votes"]] = summary[["avg_rating", "avg_votes"]].round(2)
    return summary.sort_values("avg_rating", ascending=False).reset_index()


def most_common_genre(df: pd.DataFrame) -> dict[str, Any]:
    """Return the genre with the most movies."""
    counts = movies_per_genre(df)
    if counts.empty:
        raise EDAError("No valid genres found in the dataset.")
    top = counts.iloc[0]
    return {"genre": str(top["genre"]), "movie_count": int(top["movie_count"])}


def top_rated_genre(df: pd.DataFrame, min_movies: int = 5) -> dict[str, Any]:
    """Return the genre with the highest average rating.

    Args:
        df: Cleaned DataFrame.
        min_movies: Genres with fewer movies are ignored.
    """
    summary = genre_summary(df, min_movies)
    if summary.empty:
        raise EDAError(f"No genre has at least {min_movies} movies.")
    top = summary.iloc[0]
    return {
        "genre": str(top["genre"]),
        "avg_rating": float(top["avg_rating"]),
        "movie_count": int(top["movie_count"]),
    }


# --------------------------------------------------------------------------- #
# Years
# --------------------------------------------------------------------------- #
def oldest_movie(df: pd.DataFrame) -> dict[str, Any]:
    """Return the earliest released movie (ties broken by votes)."""
    validate_eda_input(df)
    row = df.sort_values(["release_year", "votes"], ascending=[True, False]).iloc[0]
    return movie_record(row)


def newest_movie(df: pd.DataFrame) -> dict[str, Any]:
    """Return the most recently released movie (ties broken by votes)."""
    validate_eda_input(df)
    row = df.sort_values(["release_year", "votes"], ascending=[False, False]).iloc[0]
    return movie_record(row)


def movies_per_year(df: pd.DataFrame) -> pd.DataFrame:
    """Count movies per release year.

    Returns:
        DataFrame with ``release_year`` and ``movie_count``, sorted by year.
    """
    validate_eda_input(df, ("release_year",))
    counts = df["release_year"].astype(int).value_counts().sort_index()
    result = counts.rename_axis("release_year").reset_index(name="movie_count")
    result["movie_count"] = result["movie_count"].astype(int)
    return result


def movies_per_decade(df: pd.DataFrame) -> pd.DataFrame:
    """Count movies per decade (e.g. 1990 = 1990-1999).

    Returns:
        DataFrame with ``decade`` and ``movie_count``, sorted by decade.
    """
    per_year = movies_per_year(df)
    per_year["decade"] = (per_year["release_year"] // 10) * 10
    result = per_year.groupby("decade", as_index=False)["movie_count"].sum()
    result["movie_count"] = result["movie_count"].astype(int)
    return result


# --------------------------------------------------------------------------- #
# Optional columns
# --------------------------------------------------------------------------- #
def top_directors(df: pd.DataFrame, n: int = 10, min_movies: int = 2) -> pd.DataFrame:
    """Return directors with the most movies.

    Args:
        df: Cleaned DataFrame.
        n: Number of directors to return.
        min_movies: Minimum number of movies a director needs.

    Returns:
        DataFrame with ``director``, ``movie_count`` and ``avg_rating``.

    Raises:
        ColumnNotAvailableError: If the dataset has no director data.
    """
    validate_eda_input(df, ("director",))
    _check_positive_int(n, "n")
    _check_positive_int(min_movies, "min_movies")
    known = df[df["director"].astype(str) != UNKNOWN_LABEL]
    summary = known.groupby("director").agg(movie_count=("title", "size"), avg_rating=("rating", "mean"))
    summary = summary[summary["movie_count"] >= min_movies]
    summary["avg_rating"] = summary["avg_rating"].round(2)
    return summary.sort_values(["movie_count", "avg_rating"], ascending=[False, False]).head(n).reset_index()


def top_grossing_movies(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the highest-grossing movies, if gross data is available.

    Returns:
        DataFrame with title, release_year, genre and gross. The DataFrame is
        empty when the dataset has no gross column.
    """
    validate_eda_input(df)
    _check_positive_int(n, "n")
    columns = ["title", "release_year", "genre", "gross"]
    if not has_column(df, "gross"):
        return pd.DataFrame(columns=columns)
    return df.dropna(subset=["gross"]).nlargest(n, "gross")[columns].reset_index(drop=True)


def certificate_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return the number and share of movies per certificate.

    Returns:
        DataFrame with ``certificate``, ``movie_count`` and ``percentage``.

    Raises:
        ColumnNotAvailableError: If the dataset has no certificate data.
    """
    validate_eda_input(df, ("certificate",))
    counts = df["certificate"].astype(str).value_counts()
    result = counts.rename_axis("certificate").reset_index(name="movie_count")
    result["movie_count"] = result["movie_count"].astype(int)
    result["percentage"] = [safe_percentage(c, len(df)) for c in result["movie_count"]]
    return result


def correlation_matrix(df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Return the Pearson correlation matrix of numeric columns.

    Args:
        df: Cleaned DataFrame.
        columns: Columns to include. Defaults to rating, votes, release_year,
            runtime and gross (whichever are available).

    Raises:
        EDAError: If fewer than two usable numeric columns exist.
    """
    validate_eda_input(df)
    candidates = list(columns) if columns else ["rating", "votes", "release_year", "runtime", "gross"]
    usable = [c for c in candidates if has_column(df, c) and df[c].astype(float).nunique(dropna=True) > 1]
    if len(usable) < 2:
        raise EDAError("At least two numeric columns with variation are needed for a correlation.")
    return df[usable].astype(float).corr().round(3)


# --------------------------------------------------------------------------- #
# Combined report
# --------------------------------------------------------------------------- #
def run_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Run the full EDA and return all results in one dictionary.

    Analyses that need an unavailable optional column are skipped and stored
    as ``None`` instead of raising.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Dictionary of results keyed by analysis name.
    """
    validate_eda_input(df)

    def attempt(func: Any, *args: Any) -> Any:
        try:
            return func(*args)
        except EDAError as error:
            logger.info("EDA step '%s' skipped: %s", getattr(func, "__name__", func), error)
            return None

    return {
        "shape": dataset_shape(df),
        "columns": column_list(df),
        "data_types": data_types(df),
        "memory_usage_mb": memory_usage_mb(df),
        "missing_values": missing_values(df),
        "summary_statistics": summary_statistics(df),
        "unique_genres": unique_genres(df),
        "average_rating": average_rating(df),
        "highest_rating": highest_rating(df),
        "lowest_rating": lowest_rating(df),
        "most_common_genre": most_common_genre(df),
        "top_rated_genre": attempt(top_rated_genre, df),
        "oldest_movie": oldest_movie(df),
        "newest_movie": newest_movie(df),
        "movies_per_year": movies_per_year(df),
        "movies_per_genre": movies_per_genre(df),
        "average_votes": average_votes(df),
        "top_directors": attempt(top_directors, df),
        "top_rated_movies": top_rated_movies(df),
        "top_grossing_movies": top_grossing_movies(df),
        "rating_statistics": rating_statistics(df),
        "votes_statistics": votes_statistics(df),
        "runtime_statistics": attempt(runtime_statistics, df),
        "certificate_distribution": attempt(certificate_distribution, df),
        "correlation_matrix": attempt(correlation_matrix, df),
    }
