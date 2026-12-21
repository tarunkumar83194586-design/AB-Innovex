"""Tests for the Plotly and Matplotlib chart functions."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure

from utils import eda, mpl_charts, plotly_charts
from utils.ui import CHART_BUILDERS, MPL_BUILDERS

PLOTLY_FUNCTIONS = [getattr(plotly_charts, name) for name in CHART_BUILDERS.values()]


@pytest.mark.parametrize("builder", PLOTLY_FUNCTIONS, ids=lambda f: f.__name__)
def test_plotly_functions_return_figures(builder, clean_df: pd.DataFrame) -> None:
    figure = builder(clean_df)
    assert isinstance(figure, go.Figure)
    assert figure.layout.title.text


@pytest.mark.parametrize("builder", PLOTLY_FUNCTIONS, ids=lambda f: f.__name__)
def test_plotly_functions_degrade_gracefully_on_tiny_or_empty_data(builder, small_clean: pd.DataFrame) -> None:
    for data in (small_clean.head(1), small_clean.iloc[0:0]):
        # a meaningful exception is the expected, friendly outcome for tiny or empty data
        with suppress(eda.EDAError, ValueError):
            assert isinstance(builder(data), go.Figure)


def test_missing_optional_column_raises_meaningful_error(clean_df: pd.DataFrame) -> None:
    with pytest.raises(eda.ColumnNotAvailableError):
        plotly_charts.create_runtime_distribution(clean_df.drop(columns="runtime"))
    with pytest.raises(eda.ColumnNotAvailableError):
        plotly_charts.create_top_directors(clean_df.drop(columns="director"))


@pytest.mark.parametrize("name", list(MPL_BUILDERS.values()))
def test_matplotlib_functions_return_figures(name: str, clean_df: pd.DataFrame, tmp_path: Path) -> None:
    target = tmp_path / f"{name}.png"
    figure = getattr(mpl_charts, name)(clean_df, save_path=target)
    assert isinstance(figure, Figure)
    assert target.read_bytes()[:4] == b"\x89PNG"
    plt.close(figure)


def test_generate_all_charts_skips_unavailable(clean_df: pd.DataFrame, tmp_path: Path) -> None:
    saved = mpl_charts.generate_all_charts(clean_df.drop(columns=["runtime"]), tmp_path)
    assert "runtime_distribution" not in saved and len(saved) == 5
    assert all(path.exists() for path in saved.values())


def test_save_figure_rejects_non_figures(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="matplotlib Figure"):
        mpl_charts.save_figure("nope", tmp_path / "x.png")  # type: ignore[arg-type]


def test_charts_never_modify_the_data(clean_df: pd.DataFrame) -> None:
    before = clean_df.copy()
    for builder in PLOTLY_FUNCTIONS:
        builder(clean_df)
    pd.testing.assert_frame_equal(clean_df, before)
