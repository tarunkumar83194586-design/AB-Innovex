"""Tests for utils/eda.py using a small dataset with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils import eda


def test_overview_functions(small_clean: pd.DataFrame) -> None:
    assert eda.dataset_shape(small_clean)[0] == 5
    assert "title" in eda.column_list(small_clean)
    assert eda.data_types(small_clean)["rating"] == "float64"
    assert eda.memory_usage_mb(small_clean) > 0
    assert eda.missing_values(small_clean).loc["runtime", "missing_count"] == 0
    assert "rating" in eda.summary_statistics(small_clean).index


def test_known_answers(small_clean: pd.DataFrame) -> None:
    assert eda.average_rating(small_clean) == pytest.approx(8.48)
    assert eda.highest_rating(small_clean)["title"] == "The Godfather"
    assert eda.lowest_rating(small_clean)["title"] == "Jaws"
    assert eda.oldest_movie(small_clean)["release_year"] == 1972
    assert eda.newest_movie(small_clean)["title"] == "Toy Story"  # tie in 1995, more votes
    assert eda.most_common_genre(small_clean) == {"genre": "Crime", "movie_count": 2}
    assert eda.average_votes(small_clean) == pytest.approx(np.mean([1620367, 600000, 900000, 800000, 550000]), abs=0.01)


def test_genres_and_years(small_clean: pd.DataFrame) -> None:
    assert "Sci-Fi" in eda.unique_genres(small_clean)
    per_genre = eda.movies_per_genre(small_clean).set_index("genre")["movie_count"]
    assert per_genre["Crime"] == 2 and per_genre["Drama"] == 1
    per_decade = eda.movies_per_decade(small_clean).set_index("decade")["movie_count"]
    assert per_decade[1970] == 3 and per_decade[1990] == 2
    assert eda.movies_per_year(small_clean)["movie_count"].sum() == 5
    assert eda.top_rated_genre(small_clean, min_movies=1)["genre"] == "Drama"


def test_top_lists(small_clean: pd.DataFrame) -> None:
    top = eda.top_rated_movies(small_clean, n=2, min_votes=0)
    assert list(top["title"]) == ["The Godfather", "Alien"]
    assert eda.top_rated_movies(small_clean, min_votes=10_000_000).empty
    assert eda.top_directors(small_clean, n=3, min_movies=1)["director"].nunique() == 3
    assert eda.top_grossing_movies(small_clean, n=1).loc[0, "title"] == "Jaws"
    assert eda.certificate_distribution(small_clean)["percentage"].sum() == pytest.approx(100, abs=0.2)


def test_numpy_statistics_match_numpy() -> None:
    values = [1, 2, 3, 4, 100]
    stats = eda.numpy_statistics(values)
    assert stats["mean"] == pytest.approx(np.mean(values))
    assert stats["median"] == 3
    assert stats["std"] == pytest.approx(np.std(values, ddof=1), abs=1e-3)
    assert stats["variance"] == pytest.approx(np.var(values, ddof=1), abs=1e-3)
    assert stats["iqr"] == pytest.approx(stats["q3"] - stats["q1"])
    assert stats["percentiles"]["p50"] == 3
    assert eda.numpy_statistics([5])["std"] == 0.0


def test_correlation_matrix(clean_df: pd.DataFrame) -> None:
    corr = eda.correlation_matrix(clean_df)
    assert corr.shape[0] == corr.shape[1] >= 2
    assert np.allclose(np.diag(corr.to_numpy()), 1.0)


def test_run_eda_returns_everything(clean_df: pd.DataFrame) -> None:
    results = eda.run_eda(clean_df)
    assert results["shape"][0] == len(clean_df)
    assert results["top_rated_movies"].shape[0] == 10


def test_errors_are_meaningful(clean_df: pd.DataFrame) -> None:
    with pytest.raises(TypeError):
        eda.average_rating("x")  # type: ignore[arg-type]
    with pytest.raises(eda.EDAError, match="empty"):
        eda.average_rating(clean_df.iloc[0:0])
    with pytest.raises(eda.ColumnNotAvailableError):
        eda.top_directors(clean_df.drop(columns="director"))
    with pytest.raises(eda.EDAError):
        eda.numpy_statistics([])
    with pytest.raises(ValueError, match="positive integer"):
        eda.top_rated_movies(clean_df, n=0)
    assert eda.top_grossing_movies(clean_df.drop(columns="gross")).empty
