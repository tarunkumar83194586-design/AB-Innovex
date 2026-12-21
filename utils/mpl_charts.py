"""Reusable Matplotlib charts for the movie dataset.

Every ``plot_*`` function returns a Matplotlib ``Figure`` and can optionally
save it to disk. Nothing is displayed automatically; call ``plt.show()`` in a
notebook or ``plt.close(fig)`` when you are done with a figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from utils import eda
from utils.helpers import PROJECT_ROOT
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "screenshots" / "eda"
ACCENT = "#E50914"
PALETTE = ["#E50914", "#F5A623", "#4A90D9", "#50C878", "#9B59B6", "#1ABC9C", "#95A5A6"]


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _new_axes(
    title: str, xlabel: str = "", ylabel: str = "", size: tuple[float, float] = (10, 5.5)
) -> tuple[Figure, Axes]:
    """Create a styled figure and axes."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    return fig, ax


def save_figure(fig: Figure, file_path: str | Path, dpi: int = 150) -> Path:
    """Save a figure as an image, creating folders when needed.

    Args:
        fig: Figure to save.
        file_path: Destination path (``.png`` recommended).
        dpi: Resolution of the saved image.

    Returns:
        The path of the saved file.

    Raises:
        ValueError: If ``fig`` is not a Matplotlib figure.
        OSError: If the file cannot be written.
    """
    if not isinstance(fig, Figure):
        raise ValueError("'fig' must be a matplotlib Figure.")
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    logger.info("Figure saved: %s", path)
    return path


def _finish(fig: Figure, save_path: str | Path | None) -> Figure:
    """Apply a tight layout and optionally save the figure."""
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def plot_rating_histogram(df: pd.DataFrame, bins: int = 20, save_path: str | Path | None = None) -> Figure:
    """Histogram of movie ratings with the mean and median marked."""
    eda.validate_eda_input(df, ("rating",))
    fig, ax = _new_axes("Distribution of Movie Ratings", "IMDb rating", "Number of movies")
    ratings = df["rating"].to_numpy(dtype=float)
    ax.hist(ratings, bins=bins, color=ACCENT, edgecolor="white")
    ax.axvline(np.mean(ratings), color="black", linestyle="--", label=f"Mean {np.mean(ratings):.2f}")
    ax.axvline(np.median(ratings), color="#4A90D9", linestyle=":", label=f"Median {np.median(ratings):.2f}")
    ax.legend()
    return _finish(fig, save_path)


def plot_genre_bar(df: pd.DataFrame, top_n: int = 10, save_path: str | Path | None = None) -> Figure:
    """Horizontal bar chart of the most common genres."""
    counts = eda.movies_per_genre(df).head(top_n).iloc[::-1]
    fig, ax = _new_axes("Movies per Genre", "Number of movies", "")
    bars = ax.barh(counts["genre"], counts["movie_count"], color=ACCENT)
    ax.bar_label(bars, padding=3)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    return _finish(fig, save_path)


def plot_movies_per_year(df: pd.DataFrame, save_path: str | Path | None = None) -> Figure:
    """Line chart of the number of movies released each year."""
    per_year = eda.movies_per_year(df)
    fig, ax = _new_axes("Movies Released per Year", "Release year", "Number of movies")
    ax.plot(per_year["release_year"], per_year["movie_count"], color=ACCENT, linewidth=2)
    ax.fill_between(per_year["release_year"], per_year["movie_count"], color=ACCENT, alpha=0.15)
    return _finish(fig, save_path)


def plot_votes_distribution(df: pd.DataFrame, bins: int = 30, save_path: str | Path | None = None) -> Figure:
    """Histogram of votes on a log scale (vote counts are heavily skewed)."""
    eda.validate_eda_input(df, ("votes",))
    votes = df.loc[df["votes"] > 0, "votes"].to_numpy(dtype=float)
    if votes.size == 0:
        raise eda.EDAError("No positive vote counts to plot.")
    fig, ax = _new_axes("Distribution of Votes (log scale)", "Votes", "Number of movies")
    edges = np.logspace(np.log10(votes.min()), np.log10(votes.max()), bins + 1)
    ax.hist(votes, bins=edges, color="#4A90D9", edgecolor="white")
    ax.set_xscale("log")
    return _finish(fig, save_path)


def plot_runtime_distribution(df: pd.DataFrame, bins: int = 20, save_path: str | Path | None = None) -> Figure:
    """Histogram of movie runtimes in minutes.

    Raises:
        ColumnNotAvailableError: If the dataset has no runtime data.
    """
    eda.validate_eda_input(df, ("runtime",))
    fig, ax = _new_axes("Distribution of Movie Runtime", "Runtime (minutes)", "Number of movies")
    ax.hist(df["runtime"].dropna().to_numpy(dtype=float), bins=bins, color="#50C878", edgecolor="white")
    return _finish(fig, save_path)


def plot_certificate_pie(df: pd.DataFrame, top_n: int = 6, save_path: str | Path | None = None) -> Figure:
    """Pie chart of certificates; smaller groups are merged into "Other".

    Raises:
        ColumnNotAvailableError: If the dataset has no certificate data.
    """
    dist = eda.certificate_distribution(df)
    if len(dist) > top_n:
        other = dist.iloc[top_n:]["movie_count"].sum()
        dist = pd.concat(
            [dist.head(top_n), pd.DataFrame({"certificate": ["Other"], "movie_count": [other]})],
            ignore_index=True,
        )
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(
        dist["movie_count"],
        labels=dist["certificate"],
        autopct="%1.1f%%",
        startangle=90,
        colors=PALETTE[: len(dist)],
        wedgeprops={"edgecolor": "white"},
    )
    ax.set_title("Movie Certificates", fontsize=14, fontweight="bold")
    return _finish(fig, save_path)


def generate_all_charts(df: pd.DataFrame, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    """Create and save every chart, skipping those whose data is unavailable.

    Args:
        df: Cleaned DataFrame.
        output_dir: Folder for the PNG files.

    Returns:
        Mapping of chart name to the saved file path.
    """
    folder = Path(output_dir)
    charts = {
        "rating_histogram": plot_rating_histogram,
        "genre_bar": plot_genre_bar,
        "movies_per_year": plot_movies_per_year,
        "votes_distribution": plot_votes_distribution,
        "runtime_distribution": plot_runtime_distribution,
        "certificate_pie": plot_certificate_pie,
    }
    saved: dict[str, Path] = {}
    for name, func in charts.items():
        try:
            fig = func(df, save_path=folder / f"{name}.png")
        except eda.ColumnNotAvailableError as error:
            logger.info("Chart '%s' skipped: %s", name, error)
            continue
        plt.close(fig)
        saved[name] = folder / f"{name}.png"
    return saved
