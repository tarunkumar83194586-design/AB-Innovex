"""Tests for utils/filters.py: every filter and the default (no-op) state."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from utils import filters as F


@pytest.fixture
def run_filter(clean_df: pd.DataFrame):
    """Return a function that applies default criteria overridden by keyword values."""
    defaults = F.default_criteria(F.get_filter_options(clean_df))

    def _run(**overrides: Any) -> pd.DataFrame:
        return F.apply_filters(clean_df, {**defaults, **overrides})

    return _run


def test_defaults_do_not_filter(clean_df: pd.DataFrame, run_filter) -> None:
    assert len(run_filter()) == len(clean_df)


def test_options_describe_the_data(clean_df: pd.DataFrame) -> None:
    options = F.get_filter_options(clean_df)
    assert "Drama" in options["genres"] and "Unknown" in options["genres"]
    assert options["year_bounds"] == (int(clean_df["release_year"].min()), int(clean_df["release_year"].max()))
    assert options["vote_steps"][0] == 0
    assert options["runtime_bounds"] and options["certificates"] and options["directors"]


def test_genre_filter_matches_any_selected_genre(run_filter) -> None:
    result = run_filter(**{F.KEY_GENRE: ["Drama", "Comedy"]})
    assert len(result) and result["genre"].str.contains("Drama|Comedy").all()


def test_year_rating_and_votes(run_filter) -> None:
    assert run_filter(**{F.KEY_YEAR: (1990, 1999)})["release_year"].between(1990, 1999).all()
    assert run_filter(**{F.KEY_RATING: (8.0, 10.0)})["rating"].ge(8).all()
    assert run_filter(**{F.KEY_VOTES: 100_000})["votes"].ge(100_000).all()


def test_runtime_filter_and_unknown_runtime_switch(run_filter) -> None:
    strict = run_filter(**{F.KEY_RUNTIME: (90, 120), F.KEY_RUNTIME_UNKNOWN: False})
    assert strict["runtime"].between(90, 120).all()
    relaxed = run_filter(**{F.KEY_RUNTIME: (90, 120), F.KEY_RUNTIME_UNKNOWN: True})
    assert relaxed["runtime"].isna().any() and len(relaxed) > len(strict)


def test_certificate_and_director(run_filter) -> None:
    assert run_filter(**{F.KEY_CERTIFICATE: ["R"]})["certificate"].eq("R").all()
    assert run_filter(**{F.KEY_DIRECTOR: ["Steven Spielberg"]})["director"].eq("Steven Spielberg").all()


def test_search_is_case_insensitive_and_safe(run_filter) -> None:
    assert run_filter(**{F.KEY_SEARCH: "  GODFATHER "})["title"].str.contains("godfather", case=False).all()
    run_filter(**{F.KEY_SEARCH: "(["})  # regex characters must not crash
    assert run_filter(**{F.KEY_SEARCH: "zzzzqq"}).empty


def test_combined_filters_and_fresh_index(run_filter) -> None:
    result = run_filter(**{F.KEY_GENRE: ["Drama"], F.KEY_YEAR: (1990, 2000), F.KEY_VOTES: 5000})
    assert result.index.equals(pd.RangeIndex(len(result)))
    assert result["release_year"].between(1990, 2000).all() and result["votes"].ge(5000).all()


def test_missing_optional_columns_are_not_offered(clean_df: pd.DataFrame) -> None:
    options = F.get_filter_options(clean_df.drop(columns=["runtime", "director", "certificate"]))
    assert options["runtime_bounds"] is None and options["directors"] is None and options["certificates"] is None
    defaults = F.default_criteria(options)
    assert F.KEY_RUNTIME not in defaults and F.KEY_DIRECTOR not in defaults


def test_filtering_does_not_modify_the_source(clean_df: pd.DataFrame, run_filter) -> None:
    before = clean_df.copy()
    run_filter(**{F.KEY_GENRE: ["Drama"], F.KEY_SEARCH: "a"})
    pd.testing.assert_frame_equal(clean_df, before)
