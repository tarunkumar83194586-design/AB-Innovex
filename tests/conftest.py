"""Shared pytest fixtures for the Movie Ratings Analysis tests."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
logging.getLogger("streamlit").setLevel(logging.ERROR)  # silence "No runtime found" in bare mode

from utils.preprocessing import DATASET_MAX_RELEASE_YEAR, clean_dataset  # noqa: E402


@pytest.fixture(autouse=True)
def _run_from_project_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test from the project root so relative paths behave like the app."""
    monkeypatch.chdir(ROOT)


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """The bundled raw dataset."""
    return pd.read_csv(ROOT / "data" / "movies.csv")


@pytest.fixture(scope="session")
def _cleaned(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the bundled dataset once for the whole test session."""
    return clean_dataset(raw_df, DATASET_MAX_RELEASE_YEAR)


@pytest.fixture
def clean_df(_cleaned: tuple[pd.DataFrame, dict]) -> pd.DataFrame:
    """A fresh copy of the cleaned bundled dataset."""
    return _cleaned[0].copy()


@pytest.fixture
def report(_cleaned: tuple[pd.DataFrame, dict]) -> dict:
    """The cleaning report of the bundled dataset."""
    return dict(_cleaned[1])


@pytest.fixture
def small_raw() -> pd.DataFrame:
    """A small IMDb-style raw dataset with deliberate problems.

    Problems: a duplicate (Heat), an invalid year, a missing rating, messy
    whitespace, thousands separators, a "min" suffix and piped genres.
    """
    return pd.DataFrame(
        {
            "Series_Title": [
                "The Godfather",
                "Heat",
                "Heat",
                "Toy Story",
                "Bad Year",
                "Alien",
                "  Jaws  ",
                "No Rating",
            ],
            "Released_Year": ["1972", "1995", "1995", "1995", "abc", "1979", "1975", "2001"],
            "Certificate": ["A", "R", "R", "U", "PG", "R", "PG", None],
            "Runtime": ["175 min", "170 min", "170 min", "81 min", "100 min", "117 min", "124 min", "90 min"],
            "Genre": [
                "Crime, Drama",
                "Action|Crime",
                "Action|Crime",
                "Animation, Comedy",
                "Drama",
                "Horror, Sci-Fi",
                "Adventure",
                "Drama",
            ],
            "IMDB_Rating": ["9.2", "8.3", "8.3", "8.3", "6.0", "8.5", "8.1", None],
            "Director": [
                "Francis Ford Coppola",
                "Michael Mann",
                "Michael Mann",
                "John Lasseter",
                "X",
                "Ridley Scott",
                "Steven Spielberg",
                None,
            ],
            "No_of_Votes": ["1,620,367", "600,000", "600,000", "900,000", "10", "800,000", "550,000", "5"],
            "Gross": [
                "134,966,411",
                "67,436,818",
                "67,436,818",
                "191,796,233",
                None,
                "78,900,000",
                "260,000,000",
                None,
            ],
            "Overview": ["a", "b", "b", "c", "d", "e", "f", "g"],
        }
    )


@pytest.fixture
def small_clean(small_raw: pd.DataFrame) -> pd.DataFrame:
    """The cleaned version of :func:`small_raw` (5 movies)."""
    return clean_dataset(small_raw)[0]
