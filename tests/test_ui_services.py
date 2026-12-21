"""Tests for the cached UI/data service helpers (CSV export, figures, logging)."""

from __future__ import annotations

import io
import logging

import pandas as pd
import plotly.graph_objects as go
import pytest

from utils import data_service, ui
from utils.helpers import dataframe_fingerprint
from utils.loader import DataLoadError, dataset_signature
from utils.logger import get_logger


def test_csv_export_round_trip(clean_df: pd.DataFrame) -> None:
    subset = clean_df[clean_df["genre"].str.contains("Comedy")].head(50).reset_index(drop=True)
    restored = pd.read_csv(io.BytesIO(ui.to_csv_bytes(subset)))
    assert len(restored) == len(subset) and list(restored.columns) == list(subset.columns)
    assert restored["title"].tolist() == subset["title"].tolist()


def test_build_figure_is_cached_and_keyed_by_content(clean_df: pd.DataFrame) -> None:
    key = dataframe_fingerprint(clean_df)
    first = ui.build_figure("rating_distribution", clean_df, key)
    assert isinstance(first, go.Figure)
    small = clean_df.head(40)
    other = ui.build_figure("rating_distribution", small, dataframe_fingerprint(small))
    assert sum(len(t.x) for t in other.data if t.x is not None) < sum(len(t.x) for t in first.data if t.x is not None)


def test_render_mpl_png(clean_df: pd.DataFrame) -> None:
    png = ui.render_mpl_png("Rating histogram", clean_df, dataframe_fingerprint(clean_df))
    assert png[:4] == b"\x89PNG"


def test_load_clean_data_returns_cleaned_dataset() -> None:
    data = data_service.load_clean_data(dataset_signature())
    assert len(data.clean) < data.raw_shape[0]
    assert data.report["rows_after"] == len(data.clean)


def test_loading_errors_propagate_as_friendly_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> pd.DataFrame:
        raise DataLoadError("boom")

    monkeypatch.setattr(data_service, "get_dataframe", broken)
    data_service.load_clean_data.clear()
    with pytest.raises(DataLoadError):
        data_service.load_clean_data((1, 1))
    data_service.load_clean_data.clear()


def test_logger_namespace_and_messages(caplog: pytest.LogCaptureFixture, small_raw: pd.DataFrame) -> None:
    from utils.preprocessing import clean_dataset

    assert get_logger("utils.eda").name == "movie_app.eda"
    with caplog.at_level(logging.INFO, logger="movie_app"):
        clean_dataset(small_raw)
    assert any("Cleaning completed" in record.getMessage() for record in caplog.records)
