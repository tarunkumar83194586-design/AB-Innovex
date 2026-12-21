"""Dashboard page: KPI cards and interactive Plotly charts."""

from __future__ import annotations

import contextlib

import pandas as pd
import streamlit as st

from utils import eda
from utils.data_service import get_app_data
from utils.filters import filters_active, get_filtered_df
from utils.helpers import format_large_number, format_rating
from utils.ui import (
    default_min_movies,
    kpi_card,
    page_header,
    render_chart,
    render_data_table,
    render_footer,
    require_data,
)

SECTIONS = ["Ratings & Votes", "Genres", "Time & Runtime", "People & Relationships", "Data Table"]


def count_directors(df: pd.DataFrame) -> int | None:
    """Return the number of known directors, or None if unavailable."""
    if not eda.has_column(df, "director"):
        return None
    known = df["director"].astype(str)
    return int(known[known != eda.UNKNOWN_LABEL].nunique())


def render_kpis(df: pd.DataFrame, full: pd.DataFrame, active: bool) -> None:
    """Render the KPI cards (responsive: they wrap on small screens)."""
    avg_rating = eda.average_rating(df)
    rating_delta = None
    if active:
        change = round(avg_rating - eda.average_rating(full), 2)
        rating_delta = f"{change:+.2f} vs all movies" if change else None
    oldest, newest = eda.oldest_movie(df), eda.newest_movie(df)
    directors = count_directors(df)

    first = st.columns(4)
    with first[0]:
        kpi_card("Total movies", f"{len(df):,}", f"of {len(full):,} cleaned movies" if active else "in the dataset")
    with first[1]:
        kpi_card("Average rating", format_rating(avg_rating), "IMDb scale", delta=rating_delta)
    with first[2]:
        kpi_card("Total genres", f"{len(eda.unique_genres(df))}", "distinct genres")
    with first[3]:
        kpi_card("Average votes", format_large_number(eda.average_votes(df)), "per movie")

    second = st.columns(3)
    with second[0]:
        kpi_card(
            "Total directors",
            f"{directors:,}" if directors is not None else "N/A",
            "known directors" if directors is not None else "not in dataset",
        )
    with second[1]:
        kpi_card("Oldest movie", str(oldest["release_year"]), oldest["title"])
    with second[2]:
        kpi_card("Latest movie", str(newest["release_year"]), newest["title"])


def render_ratings(df: pd.DataFrame) -> None:
    """Ratings and votes charts."""
    controls = st.columns(2)
    top_n = controls[0].slider("Movies in the top-rated chart", 5, 20, 10, key="dash_top_n")
    min_votes = controls[1].select_slider(
        "Minimum votes for the top-rated chart",
        options=[0, 100, 500, 1000, 5000, 10000],
        value=1000,
        format_func=lambda v: f"{v:,}",
        key="dash_top_votes",
    )
    left, right = st.columns(2)
    with left:
        render_chart("Rating distribution", "rating_distribution", df, "How IMDb ratings are spread.", scope="dash")
    with right:
        render_chart(
            "Votes distribution",
            "votes_distribution",
            df,
            "Most movies get few votes; a few get very many.",
            scope="dash",
        )
    left, right = st.columns(2)
    with left:
        render_chart(
            "Top rated movies",
            "top_rated",
            df,
            "Highest ratings among movies with enough votes.",
            scope="dash",
            n=top_n,
            min_votes=min_votes,
        )
    with right:
        render_chart("Rating vs votes", "votes_scatter", df, "Each dot is a movie; hover for details.", scope="dash")
    render_chart_data("top-rated movies", eda.top_rated_movies(df, top_n, min_votes))


def render_chart_data(label: str, table: pd.DataFrame) -> None:
    """Offer the numbers behind a chart as an accessible table."""
    with st.expander(f"View {label} as a table"):
        if table.empty:
            st.caption("No data for the current selection.")
        else:
            st.dataframe(table, hide_index=True, use_container_width=True)


def render_genres(df: pd.DataFrame) -> None:
    """Genre charts."""
    min_movies = default_min_movies(df)
    left, right = st.columns(2)
    with left:
        render_chart("Genre distribution", "genre_distribution", df, "Number of movies per genre.", scope="dash")
    with right:
        render_chart(
            "Average rating by genre",
            "avg_rating_by_genre",
            df,
            f"Genres with at least {min_movies} movies.",
            scope="dash",
            min_movies=min_movies,
        )
    left, right = st.columns(2)
    with left:
        render_chart("Most popular genres", "popular_genres", df, "Ranked by total votes received.", scope="dash")
    with right:
        render_chart(
            "Genre comparison", "genre_comparison", df, "Rating spread for the most common genres.", scope="dash"
        )
    render_chart_data("genre statistics", eda.genre_summary(df, min_movies))


def render_time(df: pd.DataFrame) -> None:
    """Release-year and runtime charts."""
    left, right = st.columns(2)
    with left:
        render_chart(
            "Movies by release year", "movies_by_year", df, "Number of movies released each year.", scope="dash"
        )
    with right:
        render_chart(
            "Runtime distribution",
            "runtime_distribution",
            df,
            "Length of movies in minutes (only where runtime is known).",
            scope="dash",
        )


def render_people(df: pd.DataFrame) -> None:
    """Director and correlation charts."""
    left, right = st.columns(2)
    with left:
        render_chart(
            "Top directors", "top_directors", df, "Directors with the most movies (at least two).", scope="dash"
        )
    with right:
        render_chart(
            "Correlation heatmap",
            "correlation",
            df,
            "How rating, votes, year, runtime and gross relate (-1 to 1).",
            scope="dash",
        )
    if eda.has_column(df, "director"):
        with contextlib.suppress(eda.EDAError):
            render_chart_data("top directors", eda.top_directors(df))


def main() -> None:
    """Render the dashboard page."""
    data = get_app_data()
    df = get_filtered_df(data.clean)
    page_header("Dashboard", "Key metrics and interactive charts for the movies selected in the sidebar.", "📊")
    require_data(df)

    render_kpis(df, data.clean, filters_active(data.clean))
    st.write("")

    section = st.radio("Dashboard section", SECTIONS, horizontal=True, key="dash_section", label_visibility="collapsed")
    with st.spinner(f"Loading {section.lower()}..."):
        if section == SECTIONS[0]:
            render_ratings(df)
        elif section == SECTIONS[1]:
            render_genres(df)
        elif section == SECTIONS[2]:
            render_time(df)
        elif section == SECTIONS[3]:
            render_people(df)
        else:
            st.subheader("Filtered movies")
            render_data_table(df, key="dash")
    render_footer()


main()
