"""Tests for utils/insights.py."""

from __future__ import annotations

import pandas as pd
import pytest

from utils import eda, insights

EXPECTED_KEYS = {
    "highest_rated_genre",
    "most_popular_genre",
    "average_movie_rating",
    "most_common_certificate",
    "oldest_movie",
    "newest_movie",
    "top_director",
    "most_voted_movie",
    "average_runtime",
    "movies_per_decade",
}


def test_generate_insights_has_every_key(clean_df: pd.DataFrame) -> None:
    found = insights.generate_insights(clean_df)
    assert set(found) == EXPECTED_KEYS
    assert all(value is not None for value in found.values())


def test_insight_values(clean_df: pd.DataFrame) -> None:
    found = insights.generate_insights(clean_df)
    assert found["most_voted_movie"]["title"] == "The Shawshank Redemption"
    assert found["most_common_certificate"]["certificate"] == "R"
    assert found["average_movie_rating"]["average_rating"] == pytest.approx(eda.average_rating(clean_df), abs=0.01)
    assert sum(found["movies_per_decade"]["counts"].values()) == len(clean_df)


def test_missing_optional_columns_give_none(small_clean: pd.DataFrame) -> None:
    minimal = small_clean.drop(columns=["director", "runtime", "certificate"])
    found = insights.generate_insights(minimal)
    assert found["top_director"] is None and found["average_runtime"] is None
    assert found["most_common_certificate"] is None
    assert found["oldest_movie"] is not None


def test_sentences(clean_df: pd.DataFrame) -> None:
    sentences = insights.insights_to_sentences(insights.generate_insights(clean_df))
    assert len(sentences) == 10 and all(isinstance(s, str) and s.endswith(".") for s in sentences)
    assert insights.insights_to_sentences({}) == []


def test_invalid_input(clean_df: pd.DataFrame) -> None:
    with pytest.raises(eda.EDAError):
        insights.generate_insights(clean_df.iloc[0:0])
    with pytest.raises(TypeError):
        insights.generate_insights(None)  # type: ignore[arg-type]
