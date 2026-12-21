"""Tests for utils/helpers.py formatting and utility functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils.helpers import (
    dataframe_fingerprint,
    decade_from_year,
    format_currency,
    format_large_number,
    format_number,
    format_percentage,
    format_rating,
    format_runtime,
    get_current_year,
    get_timestamp,
    parse_large_number,
    safe_filename,
    safe_percentage,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1250, "1.25K"),
        (3_400_000, "3.4M"),
        (2_100_000_000, "2.1B"),
        (999, "999"),
        (-1500, "-1.5K"),
        (None, "N/A"),
        (float("nan"), "N/A"),
        (pd.NA, "N/A"),
    ],
)
def test_format_large_number(value: object, expected: str) -> None:
    assert format_large_number(value) == expected  # type: ignore[arg-type]


def test_format_number_rating_percentage() -> None:
    assert format_number(1234567.891, 1) == "1,234,567.9"
    assert format_number(None) == "N/A"
    assert format_rating(7.46) == "7.5/10"
    assert format_rating(7.46, show_scale=False) == "7.5"
    assert format_rating(np.nan) == "N/A"
    assert format_percentage(12.345) == "12.3%"


def test_format_currency() -> None:
    assert format_currency(2_500_000) == "$2.5M"
    assert format_currency(-1200, compact=False) == "-$1,200"
    assert format_currency(None) == "N/A"


@pytest.mark.parametrize(
    ("minutes", "expected"), [(135, "2h 15m"), (45, "45m"), (120, "2h"), (None, "N/A"), (-5, "N/A")]
)
def test_format_runtime(minutes: object, expected: str) -> None:
    assert format_runtime(minutes) == expected  # type: ignore[arg-type]


def test_parse_large_number() -> None:
    assert parse_large_number("1.5M") == 1_500_000
    assert parse_large_number("2,300") == 2300
    assert parse_large_number(42) == 42.0
    for bad in ("abc", None, True):
        with pytest.raises(ValueError, match="Cannot convert"):
            parse_large_number(bad)  # type: ignore[arg-type]


def test_safe_percentage_never_divides_by_zero() -> None:
    assert safe_percentage(1, 0) == 0.0
    assert safe_percentage(1, 3) == 33.3
    assert safe_percentage(None, 5) == 0.0


def test_safe_filename() -> None:
    assert safe_filename("Alien/Predator: Requiem") == "Alien_Predator_Requiem"
    assert safe_filename("2001: A Space Odyssey") == "2001_A_Space_Odyssey"
    assert safe_filename("???") == "download"
    assert len(safe_filename("x" * 200, max_length=30)) <= 30


def test_date_utilities() -> None:
    assert get_current_year() >= 2026
    assert decade_from_year(1997) == 1990
    assert len(get_timestamp()) > 8


def test_fingerprint_changes_with_content(clean_df: pd.DataFrame) -> None:
    assert dataframe_fingerprint(clean_df) == dataframe_fingerprint(clean_df.copy())
    assert dataframe_fingerprint(clean_df) != dataframe_fingerprint(clean_df.head(10))
    assert dataframe_fingerprint(clean_df.iloc[0:0]).endswith("-0")
