"""Reusable interactive Plotly charts for the movie dataset.

Every ``create_*`` function returns a ``plotly.graph_objects.Figure``; nothing
is displayed, so the figures can be shown in a notebook (``fig.show()``) or in
a Streamlit app (``st.plotly_chart(fig)``) later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils import eda

TEMPLATE = "plotly_dark"
ACCENT = "#E50914"


def _style(fig: go.Figure, title: str, height: int = 480) -> go.Figure:
    """Apply the shared look to a figure."""
    fig.update_layout(
        title={"text": title, "x": 0.02},
        template=TEMPLATE,
        height=height,
        margin={"l": 40, "r": 20, "t": 70, "b": 40},
    )
    return fig


def create_rating_distribution(df: pd.DataFrame, bins: int = 20) -> go.Figure:
    """Histogram of ratings with a box plot on top."""
    eda.validate_eda_input(df, ("rating",))
    fig = px.histogram(
        df,
        x="rating",
        nbins=bins,
        marginal="box",
        color_discrete_sequence=[ACCENT],
        labels={"rating": "IMDb rating"},
    )
    fig.update_layout(yaxis_title="Number of movies")
    return _style(fig, "Rating Distribution")


def create_genre_distribution(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Bar chart of the number of movies per genre."""
    counts = eda.movies_per_genre(df).head(top_n)
    fig = px.bar(
        counts,
        x="movie_count",
        y="genre",
        orientation="h",
        text="movie_count",
        color_discrete_sequence=[ACCENT],
        labels={"movie_count": "Number of movies", "genre": ""},
    )
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Genre Distribution")


def create_avg_rating_by_genre(df: pd.DataFrame, min_movies: int = 5) -> go.Figure:
    """Bar chart of the average rating per genre (small genres excluded)."""
    summary = eda.genre_summary(df, min_movies)
    if summary.empty:
        raise eda.EDAError(f"No genre has at least {min_movies} movies.")
    fig = px.bar(
        summary,
        x="genre",
        y="avg_rating",
        color="avg_rating",
        text="avg_rating",
        hover_data=["movie_count"],
        color_continuous_scale="Reds",
        labels={"avg_rating": "Average rating", "genre": "Genre", "movie_count": "Movies"},
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(range=[0, 10])
    return _style(fig, "Average Rating by Genre")


def create_movies_by_year(df: pd.DataFrame) -> go.Figure:
    """Line chart of movies released per year."""
    per_year = eda.movies_per_year(df)
    fig = px.area(
        per_year,
        x="release_year",
        y="movie_count",
        color_discrete_sequence=[ACCENT],
        labels={"release_year": "Release year", "movie_count": "Number of movies"},
    )
    return _style(fig, "Movies Released by Year")


def create_top_rated_movies(df: pd.DataFrame, n: int = 10, min_votes: int = 1000) -> go.Figure:
    """Horizontal bar chart of the top-rated movies."""
    top = eda.top_rated_movies(df, n, min_votes)
    if top.empty:
        raise eda.EDAError(f"No movies have at least {min_votes} votes.")
    fig = px.bar(
        top,
        x="rating",
        y="title",
        orientation="h",
        text="rating",
        hover_data=["release_year", "votes"],
        color_discrete_sequence=[ACCENT],
        labels={"rating": "IMDb rating", "title": ""},
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 10])
    return _style(fig, f"Top {len(top)} Rated Movies", height=max(380, 45 * len(top) + 120))


def create_votes_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of votes (log scale) against rating."""
    eda.validate_eda_input(df, ("votes", "rating"))
    data = df[df["votes"] > 0]
    if data.empty:
        raise eda.EDAError("No positive vote counts to plot.")
    fig = px.scatter(
        data,
        x="votes",
        y="rating",
        color="genre",
        log_x=True,
        opacity=0.65,
        hover_name="title",
        hover_data=["release_year"],
        labels={"votes": "Votes (log scale)", "rating": "IMDb rating", "genre": "Genre"},
    )
    return _style(fig, "Votes vs Rating", height=560)


def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of correlations between numeric columns."""
    corr = eda.correlation_matrix(df)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        aspect="auto",
    )
    return _style(fig, "Correlation Heatmap", height=520)


def create_runtime_distribution(df: pd.DataFrame, bins: int = 25) -> go.Figure:
    """Histogram of runtimes with a box plot on top.

    Raises:
        ColumnNotAvailableError: If the dataset has no runtime data.
    """
    eda.validate_eda_input(df, ("runtime",))
    fig = px.histogram(
        df.dropna(subset=["runtime"]),
        x="runtime",
        nbins=bins,
        marginal="box",
        color_discrete_sequence=["#50C878"],
        labels={"runtime": "Runtime (minutes)"},
    )
    fig.update_layout(yaxis_title="Number of movies")
    return _style(fig, "Runtime Distribution")


# --------------------------------------------------------------------------- #
# Dashboard charts (Phase 3)
# --------------------------------------------------------------------------- #
def create_most_popular_genres(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Bar chart of genres ranked by total votes (a measure of popularity)."""
    summary = eda.genre_summary(df).sort_values("total_votes", ascending=False).head(top_n)
    if summary.empty:
        raise eda.EDAError("No valid genres found in the data.")
    fig = px.bar(
        summary,
        x="total_votes",
        y="genre",
        orientation="h",
        hover_data=["movie_count", "avg_rating"],
        color_discrete_sequence=["#F5A623"],
        labels={"total_votes": "Total votes", "genre": "", "movie_count": "Movies", "avg_rating": "Avg rating"},
    )
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Most Popular Genres (by total votes)")


def create_top_directors(df: pd.DataFrame, n: int = 10, min_movies: int = 2) -> go.Figure:
    """Bar chart of the directors with the most movies, coloured by average rating.

    Raises:
        ColumnNotAvailableError: If the dataset has no director data.
    """
    top = eda.top_directors(df, n, min_movies)
    if top.empty:
        raise eda.EDAError(f"No director has at least {min_movies} movies in the current data.")
    fig = px.bar(
        top,
        x="movie_count",
        y="director",
        orientation="h",
        text="movie_count",
        color="avg_rating",
        color_continuous_scale="Reds",
        labels={"movie_count": "Number of movies", "director": "", "avg_rating": "Avg rating"},
    )
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Top Directors", height=max(380, 45 * len(top) + 120))


def create_votes_distribution(df: pd.DataFrame, bins: int = 30) -> go.Figure:
    """Histogram of votes on a logarithmic axis (vote counts are very skewed)."""
    eda.validate_eda_input(df, ("votes",))
    votes = df.loc[df["votes"] > 0, "votes"].to_numpy(dtype=float)
    if votes.size < 2 or votes.min() == votes.max():
        raise eda.EDAError("Not enough different vote counts to draw a distribution.")
    edges = np.logspace(np.log10(votes.min()), np.log10(votes.max()), bins + 1)
    counts, _ = np.histogram(votes, bins=edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            width=np.diff(edges),
            marker_color="#4A90D9",
            hovertemplate="~%{x:,.0f} votes<br>%{y} movies<extra></extra>",
        )
    )
    fig.update_xaxes(type="log", title="Votes (log scale)")
    fig.update_yaxes(title="Number of movies")
    return _style(fig, "Votes Distribution")


def create_genre_comparison(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Box plots comparing the rating spread of the most common genres."""
    exploded = eda.explode_genres(df)
    top_genres = exploded["genre"].value_counts().head(top_n).index
    if len(top_genres) == 0:
        raise eda.EDAError("No valid genres found in the data.")
    data = exploded[exploded["genre"].isin(top_genres)]
    order = data.groupby("genre")["rating"].median().sort_values(ascending=False).index.tolist()
    fig = px.box(
        data,
        x="genre",
        y="rating",
        points=False,
        category_orders={"genre": order},
        color_discrete_sequence=["#F5A623"],
        hover_data=["title"],
        labels={"genre": "Genre", "rating": "IMDb rating"},
    )
    return _style(fig, "Genre Comparison (rating spread)")


def create_movies_per_decade(df: pd.DataFrame) -> go.Figure:
    """Bar chart of the number of movies released in each decade."""
    per_decade = eda.movies_per_decade(df).copy()
    per_decade["label"] = per_decade["decade"].astype(int).astype(str) + "s"
    fig = px.bar(
        per_decade,
        x="label",
        y="movie_count",
        text="movie_count",
        color_discrete_sequence=[ACCENT],
        labels={"label": "Decade", "movie_count": "Number of movies"},
    )
    return _style(fig, "Movies Released per Decade")
