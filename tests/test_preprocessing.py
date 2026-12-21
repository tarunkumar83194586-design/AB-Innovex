"""Tests for utils/preprocessing.py: the cleaning pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from utils.preprocessing import (
    InvalidNumericColumnError,
    InvalidYearError,
    MissingColumnsError,
    PreprocessingError,
    clean_column_names,
    clean_dataset,
    coerce_numeric,
    convert_release_year,
    detect_columns,
    prepare_dataset,
)


def test_clean_column_names() -> None:
    df = pd.DataFrame({"IMDB Rating": [1], " Release-Date ": [2]})
    assert list(clean_column_names(df).columns) == ["imdb_rating", "release_date"]


def test_detects_imdb_style_columns(small_raw: pd.DataFrame) -> None:
    detected = detect_columns(clean_column_names(small_raw))
    assert detected["title"] == "series_title"
    assert detected["votes"] == "no_of_votes"
    assert detected["release_year"] == "released_year"
    assert detected["gross"] == "gross"


def test_movielens_style_columns() -> None:
    raw = pd.DataFrame(
        {
            "title": ["Toy Story"],
            "genres": ["Animation|Children"],
            "average_rating": [3.9],
            "rating_count": [100],
            "year": [1995],
        }
    )
    clean, _ = clean_dataset(raw)
    assert clean.loc[0, "genre"] == "Animation, Children"
    assert clean.loc[0, "votes"] == 100


def test_small_dataset_cleaning(small_raw: pd.DataFrame) -> None:
    clean, report = clean_dataset(small_raw)
    assert list(clean["title"]) == ["The Godfather", "Heat", "Toy Story", "Alien", "Jaws"]
    assert report["rows_before"] == 8 and report["rows_after"] == 5 and report["rows_removed"] == 3
    assert report["duplicate_rows_removed"] == 1
    assert clean["release_year"].dtype == "Int64"
    assert clean.loc[0, "votes"] == 1_620_367
    assert clean.loc[0, "runtime"] == 175
    assert clean.loc[1, "genre"] == "Action, Crime"
    assert clean.index.equals(pd.RangeIndex(5))


def test_report_is_consistent(clean_df: pd.DataFrame, report: dict) -> None:
    assert report["rows_after"] == len(clean_df)
    assert report["rows_before"] - report["rows_after"] == report["rows_removed"]
    assert report["total_missing_values_fixed"] == sum(report["missing_values_fixed"].values())
    assert "release_years_repaired" in report and "columns_cleaned" in report


def test_bundled_dataset_values_are_valid(clean_df: pd.DataFrame) -> None:
    assert clean_df["rating"].between(0, 10).all()
    assert (clean_df["votes"] >= 0).all()
    assert clean_df["release_year"].between(1888, 2011).all()
    assert not clean_df[["title", "genre", "rating", "release_year"]].isna().any().any()
    assert not clean_df.duplicated(["title", "release_year"]).any()


def test_wrong_century_years_are_repaired(raw_df: pd.DataFrame, clean_df: pd.DataFrame, report: dict) -> None:
    assert report["release_years_repaired"] > 0
    assert int(clean_df["release_year"].min()) == 1915


@pytest.mark.parametrize(
    ("values", "expected"),
    [(["1,234", "142 min", "$1.5M", "abc", None], [1234.0, 142.0, 1_500_000.0, None, None])],
)
def test_coerce_numeric(values: list, expected: list) -> None:
    result = coerce_numeric(pd.Series(values, dtype=object)).tolist()
    for got, want in zip(result, expected, strict=True):
        assert (pd.isna(got) and want is None) or got == want


def test_invalid_ratings_are_removed(small_raw: pd.DataFrame) -> None:
    small_raw.loc[0, "IMDB_Rating"] = "15"  # impossible rating
    clean, report = clean_dataset(small_raw)
    assert "The Godfather" not in set(clean["title"])
    assert report["invalid_values_fixed"]["rating"] == 1


def test_missing_genres_become_unknown(small_raw: pd.DataFrame) -> None:
    small_raw.loc[0, "Genre"] = "N/A"
    clean, report = clean_dataset(small_raw)
    assert clean.loc[0, "genre"] == "Unknown"
    assert report["missing_values_fixed"]["genre"] == 1


def test_release_year_formats() -> None:
    df = pd.DataFrame({"release_year": ["1999", 2001.0, "Jun 12 1998", "(2019)", "1998-06-12", "n/a"]})
    years = convert_release_year(df, max_year=2025)["release_year"].tolist()
    assert years[:5] == [1999, 2001, 1998, 2019, 1998]
    assert pd.isna(years[5])


def test_prepare_dataset_is_backwards_compatible(small_raw: pd.DataFrame) -> None:
    assert len(prepare_dataset(small_raw)) == 5


def test_missing_required_columns() -> None:
    with pytest.raises(MissingColumnsError, match="missing required columns"):
        clean_dataset(pd.DataFrame({"a": [1], "b": [2]}))


def test_non_numeric_rating_column(small_raw: pd.DataFrame) -> None:
    small_raw["IMDB_Rating"] = "abc"
    with pytest.raises(InvalidNumericColumnError, match="rating"):
        clean_dataset(small_raw)


def test_no_valid_years(small_raw: pd.DataFrame) -> None:
    small_raw["Released_Year"] = "n/a"
    with pytest.raises(InvalidYearError):
        clean_dataset(small_raw)


def test_empty_and_wrong_input_types() -> None:
    with pytest.raises(PreprocessingError, match="empty"):
        clean_dataset(pd.DataFrame())
    with pytest.raises(TypeError):
        clean_dataset("not a dataframe")  # type: ignore[arg-type]


def test_unrealistic_max_year() -> None:
    with pytest.raises(ValueError, match="max_release_year"):
        clean_dataset(pd.DataFrame({"title": ["a"], "genre": ["b"], "rating": [1], "votes": [1], "year": [1999]}), 100)
