"""Data cleaning pipeline for the movie dataset.

The pipeline detects and standardizes columns from common movie datasets
(IMDb, MovieLens, TMDB), cleans text and numeric values, removes impossible
or duplicate records and produces a cleaning report.

Phase 1 functions (``prepare_dataset`` and friends) keep their signatures,
so existing code continues to work.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.loader import DEFAULT_DATA_PATH, get_dataframe
from utils.logger import get_logger

logger = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS: list[str] = ["title", "genre", "rating", "votes", "release_year"]
OPTIONAL_COLUMNS: list[str] = ["director", "runtime", "gross", "certificate", "overview"]
STANDARD_COLUMNS: list[str] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

# Maps standard names to known names used by IMDb / MovieLens / TMDB-style
# datasets. Names are listed by priority (already in snake_case).
COLUMN_ALIASES: dict[str, list[str]] = {
    "title": [
        "title",
        "series_title",
        "movie_title",
        "movie_name",
        "movie",
        "name",
        "original_title",
        "primary_title",
    ],
    "genre": ["genre", "genres", "major_genre", "main_genre"],
    "rating": [
        "rating",
        "imdb_rating",
        "average_rating",
        "avg_rating",
        "vote_average",
        "averagerating",
        "score",
    ],
    "votes": [
        "votes",
        "imdb_votes",
        "no_of_votes",
        "vote_count",
        "numvotes",
        "num_votes",
        "rating_count",
    ],
    "release_year": [
        "release_year",
        "released_year",
        "year",
        "startyear",
        "start_year",
        "release_date",
        "released",
        "date",
    ],
    "director": ["director", "directors", "director_name"],
    "runtime": [
        "runtime",
        "running_time_min",
        "runtime_min",
        "runtime_minutes",
        "runtimeminutes",
        "duration",
        "length",
    ],
    "gross": ["gross", "worldwide_gross", "us_gross", "revenue", "box_office", "boxoffice"],
    "certificate": ["certificate", "mpaa_rating", "content_rating", "age_rating", "rated"],
    "overview": ["overview", "plot", "description", "synopsis", "storyline"],
}

MIN_RATING, MAX_RATING = 0.0, 10.0
MIN_RELEASE_YEAR = 1888  # first motion picture
# The bundled movies.csv was collected in 2011. Its source stored two-digit
# years with the wrong century (e.g. "Wings" 1927 -> 2027), so dates after
# this year are repaired by subtracting 100 years.
DATASET_MAX_RELEASE_YEAR = 2011
MIN_RUNTIME, MAX_RUNTIME = 1.0, 600.0  # minutes

_PLACEHOLDERS = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "n.a.",
    "-",
    "--",
    "?",
    "unknown",
    "(no genres listed)",
    "<na>",
    "not available",
    "not rated",
    "unrated",
}
_NUMBER_PATTERN = r"^\D*?(-?\d+(?:\.\d+)?)\s*([kKmMbB])?(?![A-Za-z])"
_YEAR_PATTERN = r"(?<!\d)(1[89]\d{2}|2[01]\d{2})(?!\d)"
_SUFFIX_MULTIPLIERS = {"k": 1e3, "m": 1e6, "b": 1e9}


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class PreprocessingError(Exception):
    """Raised when the dataset cannot be prepared for analysis."""


class MissingColumnsError(PreprocessingError):
    """Raised when required columns cannot be found in the dataset."""


class InvalidNumericColumnError(PreprocessingError):
    """Raised when a numeric column contains no usable numbers."""


class InvalidYearError(PreprocessingError):
    """Raised when the release year column contains no valid years."""


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_dataframe(df: pd.DataFrame) -> None:
    """Check that the input is a non-empty DataFrame.

    Args:
        df: Object to validate.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        PreprocessingError: If the DataFrame has no rows or no columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty or len(df.columns) == 0:
        raise PreprocessingError("The dataset is empty, so there is nothing to prepare.")


# --------------------------------------------------------------------------- #
# Column handling
# --------------------------------------------------------------------------- #
def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Convert column names to lowercase snake_case.

    Args:
        df: Input DataFrame.

    Returns:
        A copy of the DataFrame with cleaned column names.
    """
    validate_dataframe(df)
    cleaned = df.copy()
    cleaned.columns = [re.sub(r"[^0-9a-z]+", "_", str(col).strip().lower()).strip("_") for col in cleaned.columns]
    return cleaned


def detect_columns(df: pd.DataFrame) -> dict[str, str]:
    """Detect which dataset column matches each standard column.

    Args:
        df: DataFrame whose columns are already in snake_case.

    Returns:
        Mapping of ``standard_name -> existing_column_name`` for every
        standard column that could be matched.
    """
    detected: dict[str, str] = {}
    used: set[str] = set()
    for standard_name, aliases in COLUMN_ALIASES.items():
        match = next((a for a in aliases if a in df.columns and a not in used), None)
        if match is not None:
            detected[standard_name] = match
            used.add(match)
    return detected


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename dataset-specific columns to the project's standard names.

    Args:
        df: DataFrame with snake_case column names.

    Returns:
        DataFrame in which every detected column uses its standard name.

    Raises:
        MissingColumnsError: If a required column cannot be identified.
    """
    validate_dataframe(df)
    detected = detect_columns(df)
    missing = [col for col in REQUIRED_COLUMNS if col not in detected]
    if missing:
        raise MissingColumnsError(
            f"The dataset is missing required columns: {', '.join(missing)}. "
            f"Available columns: {', '.join(map(str, df.columns))}."
        )
    rename_map = {src: std for std, src in detected.items() if src != std}
    return df.rename(columns=rename_map)


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
def trim_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Trim and collapse whitespace in all text columns.

    Placeholder values such as ``"N/A"`` or ``"None"`` become missing values.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with clean text columns stored as pandas ``string`` dtype.
    """
    cleaned = df.copy()
    for column in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[column]) or pd.api.types.is_string_dtype(cleaned[column]):
            text = cleaned[column].astype("string").str.strip()
            text = text.str.replace(r"\s+", " ", regex=True)
            cleaned[column] = text.mask(text.str.lower().isin(_PLACEHOLDERS), pd.NA)
    return cleaned


def _normalize_genre(value: Any) -> Any:
    """Normalize one genre string (separators, casing, duplicates)."""
    if pd.isna(value):
        return pd.NA
    parts = [part.strip().title() for part in re.split(r"[|;,]", str(value))]
    parts = [part for part in parts if re.search(r"[A-Za-z]", part)]
    return ", ".join(dict.fromkeys(parts)) if parts else pd.NA


def clean_genre_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize genres to ``"Action, Drama"`` style; invalid genres become missing.

    Args:
        df: DataFrame containing a ``genre`` column.

    Returns:
        DataFrame with a cleaned ``genre`` column.
    """
    cleaned = df.copy()
    cleaned["genre"] = pd.Series([_normalize_genre(v) for v in cleaned["genre"]], index=cleaned.index, dtype="string")
    return cleaned


# --------------------------------------------------------------------------- #
# Numeric cleaning
# --------------------------------------------------------------------------- #
def coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert a series to floats, tolerating symbols such as ``$``, ``,`` or ``min``.

    Understands ``K``/``M``/``B`` suffixes (``"1.5M"`` -> 1500000).
    Unparseable values become NaN.

    Args:
        series: Values to convert.

    Returns:
        Float series with NaN for invalid entries.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)

    text = series.astype(object).astype(str).str.replace(",", "", regex=False)
    parts = text.str.extract(_NUMBER_PATTERN)
    numbers = pd.to_numeric(parts[0], errors="coerce")
    multipliers = pd.to_numeric(parts[1].str.lower().map(_SUFFIX_MULTIPLIERS), errors="coerce").fillna(1.0)
    return (numbers * multipliers).astype(float)


def convert_rating_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert ``rating`` and ``votes`` to numeric types.

    Args:
        df: DataFrame containing ``rating`` and ``votes`` columns.

    Returns:
        DataFrame with float ``rating`` and ``votes`` columns.

    Raises:
        InvalidNumericColumnError: If a column has no usable numeric values.
    """
    converted = df.copy()
    for column in ("rating", "votes"):
        converted[column] = coerce_numeric(converted[column])
        if converted[column].notna().sum() == 0:
            raise InvalidNumericColumnError(f"Column '{column}' does not contain any valid numeric values.")
    return converted


def convert_optional_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the optional ``runtime`` and ``gross`` columns when present.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with float ``runtime`` / ``gross`` columns.
    """
    converted = df.copy()
    for column in ("runtime", "gross"):
        if column in converted.columns:
            converted[column] = coerce_numeric(converted[column])
    return converted


def _convert_year(df: pd.DataFrame, max_year: int | None = None) -> tuple[pd.DataFrame, int]:
    """Convert release years to ``Int64`` and repair wrong-century years.

    Returns the converted DataFrame and the number of repaired years.
    """
    latest = date.today().year if max_year is None else int(max_year)
    if latest < MIN_RELEASE_YEAR:
        raise ValueError(f"'max_release_year' must be at least {MIN_RELEASE_YEAR}.")

    converted = df.copy()
    extracted = converted["release_year"].astype(object).astype(str).str.extract(_YEAR_PATTERN)[0]
    years = pd.to_numeric(extracted, errors="coerce")

    # Years in the future usually come from two-digit years read as 20xx.
    wrong_century = (years > latest) & ((years - 100) >= MIN_RELEASE_YEAR)
    years = years.mask(wrong_century, years - 100)
    years = years.where(years.between(MIN_RELEASE_YEAR, latest))

    if years.notna().sum() == 0:
        raise InvalidYearError(f"No valid release years were found (expected {MIN_RELEASE_YEAR}-{latest}).")
    repaired = int(wrong_century.sum())
    if repaired:
        logger.warning("Repaired %d release years with a wrong century.", repaired)
    converted["release_year"] = years.astype("Int64")
    return converted, repaired


def convert_release_year(df: pd.DataFrame, max_year: int | None = None) -> pd.DataFrame:
    """Convert ``release_year`` to a nullable integer year.

    Handles plain years (``1999``), floats (``1999.0``) and full dates
    (``"Jun 12 1998"``, ``"1998-06-12"``, ``"(2019)"``). Years later than
    ``max_year`` are treated as wrong-century errors and shifted back 100
    years; anything still outside 1888-``max_year`` becomes missing.

    Args:
        df: DataFrame containing a ``release_year`` column.
        max_year: Latest valid year. Defaults to the current year.

    Returns:
        DataFrame with ``release_year`` stored as ``Int64``.

    Raises:
        InvalidYearError: If no valid year can be found at all.
        ValueError: If ``max_year`` is unrealistic.
    """
    return _convert_year(df, max_year)[0]


def remove_impossible_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace impossible numeric values with missing values.

    Rules: rating must be 0-10, votes >= 0, runtime 1-600 minutes, gross > 0.

    Args:
        df: DataFrame with numeric columns already converted.

    Returns:
        Tuple of the cleaned DataFrame and ``{column: values_replaced}``.
    """
    cleaned = df.copy()
    rules = {
        "rating": lambda s: ~s.between(MIN_RATING, MAX_RATING),
        "votes": lambda s: s < 0,
        "runtime": lambda s: ~s.between(MIN_RUNTIME, MAX_RUNTIME),
        "gross": lambda s: s <= 0,
    }
    fixed: dict[str, int] = {}
    for column, is_invalid in rules.items():
        if column not in cleaned.columns:
            continue
        mask = cleaned[column].notna() & is_invalid(cleaned[column])
        if mask.any():
            cleaned.loc[mask, column] = np.nan
            fixed[column] = int(mask.sum())
    return cleaned, fixed


# --------------------------------------------------------------------------- #
# Duplicates and missing values
# --------------------------------------------------------------------------- #
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop fully duplicated rows and reset the index.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame without duplicate rows.
    """
    validate_dataframe(df)
    return df.drop_duplicates().reset_index(drop=True)


def remove_duplicate_movies(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that repeat the same title and release year (case-insensitive).

    Args:
        df: DataFrame with ``title`` and ``release_year`` columns.

    Returns:
        DataFrame with one row per title and year.
    """
    keys = pd.DataFrame({"title": df["title"].astype("string").str.lower(), "year": df["release_year"]})
    return df.loc[~keys.duplicated()].reset_index(drop=True)


def _handle_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop unusable rows and fill fixable gaps; also return what was changed."""
    handled = df.copy()
    stats: dict[str, Any] = {"dropped": {}, "filled": {}}

    for column in ("title", "rating", "release_year"):
        stats["dropped"][column] = int(handled[column].isna().sum())
    handled = handled.dropna(subset=["title", "rating", "release_year"])

    fills: dict[str, Any] = {"genre": "Unknown", "votes": 0}
    for column in ("director", "certificate"):
        if column in handled.columns:
            fills[column] = "Unknown"
    if "overview" in handled.columns:
        fills["overview"] = ""

    for column, value in fills.items():
        count = int(handled[column].isna().sum())
        if count:
            stats["filled"][column] = count
            handled[column] = handled[column].fillna(value)

    return handled.reset_index(drop=True), stats


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the key columns.

    Rows without a title, rating or release year are removed. Missing genres,
    directors and certificates become ``"Unknown"``, missing votes become 0
    and missing overviews become empty text. Runtime and gross stay missing
    because inventing them would distort the analysis.

    Args:
        df: DataFrame with standardized columns.

    Returns:
        DataFrame with missing values handled.
    """
    return _handle_missing(df)[0]


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def _finalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply final dtypes and put the standard columns first."""
    final = df.copy()
    final["votes"] = final["votes"].round().astype("int64")
    for column in ("title", "genre", "director", "certificate", "overview"):
        if column in final.columns:
            final[column] = final[column].astype("string")
    ordered = [c for c in STANDARD_COLUMNS if c in final.columns]
    extras = [c for c in final.columns if c not in ordered]
    return final[ordered + extras].reset_index(drop=True)


def clean_dataset(df: pd.DataFrame, max_release_year: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete cleaning pipeline and build a cleaning report.

    Steps: standardize columns, trim text, convert numeric/year columns,
    clean genres, remove impossible values, remove duplicates, handle missing
    values and reset the index.

    Args:
        df: Raw DataFrame from the loader.
        max_release_year: Latest valid release year (defaults to the current
            year). Later years are repaired as wrong-century errors.

    Returns:
        Tuple ``(clean_df, report)``. The report contains ``rows_before``,
        ``rows_after``, ``rows_removed``, ``duplicate_rows_removed``,
        ``missing_values_fixed``, ``columns_cleaned`` and more details.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        PreprocessingError: If the data is empty or no usable rows remain.
        MissingColumnsError: If required columns are missing.
        InvalidNumericColumnError: If rating or votes are not numeric.
        InvalidYearError: If no valid release year exists.
    """
    validate_dataframe(df)
    rows_before = len(df)

    cleaned = clean_column_names(df)
    detected = detect_columns(cleaned)
    renamed = {std: src for std, src in detected.items() if std != src}
    cleaned = standardize_columns(cleaned)

    cleaned = trim_whitespace(cleaned)
    cleaned = convert_rating_columns(cleaned)
    cleaned = convert_optional_numeric(cleaned)
    cleaned, years_repaired = _convert_year(cleaned, max_release_year)

    genre_missing_before = int(cleaned["genre"].isna().sum())
    cleaned = clean_genre_column(cleaned)
    invalid_genres = int(cleaned["genre"].isna().sum()) - genre_missing_before

    cleaned, invalid_values = remove_impossible_values(cleaned)
    if invalid_genres:
        invalid_values["genre"] = invalid_genres

    after_full = len(remove_duplicates(cleaned))
    cleaned = remove_duplicates(cleaned)
    full_duplicates = rows_before - after_full

    cleaned, missing_stats = _handle_missing(cleaned)
    rows_before_title_dedup = len(cleaned)
    cleaned = remove_duplicate_movies(cleaned)
    title_duplicates = rows_before_title_dedup - len(cleaned)

    if cleaned.empty:
        raise PreprocessingError("No valid rows remain after cleaning. Check the rating and year columns.")

    cleaned = _finalize_dtypes(cleaned)
    logger.info(
        "Cleaning completed: %d -> %d rows (%d duplicates removed, %d missing values filled, %d years repaired)",
        rows_before,
        len(cleaned),
        full_duplicates + title_duplicates,
        sum(missing_stats["filled"].values()),
        years_repaired,
    )
    if invalid_values:
        logger.warning("Invalid values replaced: %s", invalid_values)
    report: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "rows_removed": rows_before - len(cleaned),
        "duplicate_rows_removed": full_duplicates + title_duplicates,
        "duplicate_breakdown": {
            "exact_duplicates": full_duplicates,
            "same_title_and_year": title_duplicates,
        },
        "rows_removed_missing_required": missing_stats["dropped"],
        "missing_values_fixed": missing_stats["filled"],
        "total_missing_values_fixed": int(sum(missing_stats["filled"].values())),
        "invalid_values_fixed": invalid_values,
        "release_years_repaired": years_repaired,
        "missing_values_remaining": {
            col: int(cleaned[col].isna().sum())
            for col in ("runtime", "gross")
            if col in cleaned.columns and cleaned[col].isna().any()
        },
        "columns_cleaned": [c for c in STANDARD_COLUMNS if c in cleaned.columns],
        "columns_renamed": renamed,
    }
    return cleaned, report


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the cleaned DataFrame (Phase 1 compatible entry point).

    Args:
        df: Raw DataFrame from the loader.

    Returns:
        A clean DataFrame ready for analysis.
    """
    return clean_dataset(df)[0]


def load_clean_dataset(
    file_path: str | Path = DEFAULT_DATA_PATH,
    max_release_year: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV file and clean it in one step.

    Args:
        file_path: Path to the CSV file. Defaults to ``data/movies.csv``.
        max_release_year: Latest valid release year. For the bundled dataset
            it defaults to ``DATASET_MAX_RELEASE_YEAR``; otherwise the
            current year is used.

    Returns:
        Tuple ``(clean_df, cleaning_report)``.

    Raises:
        DataLoadError: If the file is missing, empty or not a valid CSV.
        PreprocessingError: If the data cannot be cleaned.
    """
    if max_release_year is None and Path(file_path).resolve() == Path(DEFAULT_DATA_PATH).resolve():
        max_release_year = DATASET_MAX_RELEASE_YEAR
    return clean_dataset(get_dataframe(file_path), max_release_year)
