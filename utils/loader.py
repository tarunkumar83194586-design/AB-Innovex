"""Data loading utilities for the Movie Ratings Analysis project."""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "movies.csv"
ENCODINGS: tuple[str, ...] = ("utf-8-sig", "latin-1")  # utf-8-sig also strips a BOM


class DataLoadError(Exception):
    """Raised when the dataset cannot be loaded or is unusable."""


def _fail(message: str, cause: Exception | None = None) -> NoReturn:
    """Log an error and raise :class:`DataLoadError`."""
    logger.error(message)
    raise DataLoadError(message) from cause


def file_exists(file_path: str | Path) -> bool:
    """Check whether a file exists on disk.

    Args:
        file_path: Path to the file.

    Returns:
        True if the path points to an existing file, otherwise False.
    """
    return Path(file_path).is_file()


def dataset_signature(file_path: str | Path = DEFAULT_DATA_PATH) -> tuple[int, int] | None:
    """Return ``(modified_time_ns, size_bytes)`` for a file, or None if unreadable.

    The signature is used as a cache key so cached data refreshes automatically
    when the CSV file changes.
    """
    try:
        stats = Path(file_path).stat()
    except OSError:
        return None
    return stats.st_mtime_ns, stats.st_size


def load_csv(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame with friendly error handling.

    Tries UTF-8 first (including files with a byte-order mark) and falls back
    to Latin-1 for files saved in older encodings.

    Args:
        file_path: Path to the CSV file. Defaults to ``data/movies.csv``.

    Returns:
        The loaded DataFrame.

    Raises:
        DataLoadError: If the file is missing, is not a CSV, is empty,
            or cannot be parsed.
    """
    path = Path(file_path)

    if not file_exists(path):
        _fail(f"Dataset not found at '{path}'. Make sure 'data/movies.csv' exists in the project folder.")

    if path.suffix.lower() != ".csv":
        _fail(f"Unsupported file type '{path.suffix}'. Please provide a .csv file.")

    dataframe: pd.DataFrame | None = None
    for encoding in ENCODINGS:
        try:
            dataframe = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError:
            logger.warning("Could not decode '%s' as %s; trying the next encoding.", path.name, encoding)
        except pd.errors.EmptyDataError as exc:
            _fail("The dataset file is empty.", exc)
        except pd.errors.ParserError as exc:
            _fail(f"The CSV file is malformed: {exc}", exc)
        except (OSError, ValueError) as exc:
            _fail(f"Could not read the dataset file: {exc}", exc)

    if dataframe is None:
        _fail("The CSV file could not be decoded with any supported encoding.")

    if dataframe.empty:
        _fail("The dataset was loaded but contains no rows.")

    logger.info("Dataset loaded: %s (%d rows, %d columns)", path.name, len(dataframe), dataframe.shape[1])
    return dataframe


def get_dataframe(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Return the movie dataset as a DataFrame.

    This is a thin wrapper around :func:`load_csv` and is the function the
    rest of the application should call.

    Args:
        file_path: Optional custom path to a CSV file.

    Returns:
        The raw movie DataFrame.
    """
    return load_csv(file_path)
