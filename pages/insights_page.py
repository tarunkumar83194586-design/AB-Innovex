"""Insights page: automatic findings shown as cards and charts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from utils import eda
from utils import insights as insights_engine
from utils.data_service import get_app_data, get_insights
from utils.filters import get_filtered_df
from utils.helpers import format_large_number, format_number, format_rating, format_runtime
from utils.ui import default_min_movies, insight_card, page_header, render_chart, render_footer, require_data

NOT_AVAILABLE = ("N/A", "Not available for the current data.")
Info = dict[str, Any]
Card = tuple[str, str, str, str]


def top_rated_movie(df: pd.DataFrame) -> Info:
    """Best-rated movie, preferring movies with at least 1,000 votes."""
    ranked = eda.top_rated_movies(df, n=1, min_votes=1000)
    if ranked.empty:
        return eda.highest_rating(df)
    row = ranked.iloc[0]
    return {
        "title": row["title"],
        "release_year": int(row["release_year"]),
        "rating": float(row["rating"]),
        "votes": int(row["votes"]),
    }


def most_common_genre(df: pd.DataFrame) -> Info | None:
    """Most common genre, or None if no valid genre exists."""
    try:
        return eda.most_common_genre(df)
    except eda.EDAError:
        return None


# Each spec: (icon, title, source, headline, detail). ``source`` is an insight
# name, or a function that computes the information from the DataFrame.
Source = str | Callable[[pd.DataFrame], Info | None]
SPECS: list[tuple[str, str, Source, Callable[[Info], Any], Callable[[Info], Any]]] = [
    (
        "⭐",
        "Highest rated genre",
        "highest_rated_genre",
        lambda i: i["genre"],
        lambda i: f"Average {format_rating(i['avg_rating'])} across {i['movie_count']:,} movies",
    ),
    ("🎭", "Most common genre", most_common_genre, lambda i: i["genre"], lambda i: f"{i['movie_count']:,} movies"),
    (
        "🔥",
        "Most popular genre",
        "most_popular_genre",
        lambda i: i["genre"],
        lambda i: f"{format_large_number(i['total_votes'])} votes in total",
    ),
    (
        "🏆",
        "Top rated movie",
        top_rated_movie,
        lambda i: i["title"],
        lambda i: f"{format_rating(i['rating'])} · {i['release_year']} · {format_number(i['votes'])} votes",
    ),
    (
        "🗳️",
        "Most voted movie",
        "most_voted_movie",
        lambda i: i["title"],
        lambda i: f"{format_number(i['votes'])} votes · rated {format_rating(i['rating'])}",
    ),
    (
        "📈",
        "Average rating",
        "average_movie_rating",
        lambda i: format_rating(i["average_rating"]),
        lambda i: f"Median {i['median']} · spread (std) {i['std']}",
    ),
    (
        "🎬",
        "Top director",
        "top_director",
        lambda i: i["director"],
        lambda i: f"{i['movie_count']} movies · average {format_rating(i['avg_rating'])}",
    ),
    (
        "⏱️",
        "Average runtime",
        "average_runtime",
        lambda i: format_runtime(i["average_minutes"]),
        lambda i: f"Based on {i['movies_with_runtime']:,} movies with a known runtime",
    ),
    (
        "🔞",
        "Most common certificate",
        "most_common_certificate",
        lambda i: i["certificate"],
        lambda i: f"{i['percentage']}% of movies",
    ),
    ("📜", "Oldest movie", "oldest_movie", lambda i: i["title"], lambda i: f"Released in {i['release_year']}"),
    ("🆕", "Newest movie", "newest_movie", lambda i: i["title"], lambda i: f"Released in {i['release_year']}"),
    (
        "🗓️",
        "Busiest decade",
        "movies_per_decade",
        lambda i: f"{i['busiest_decade']}s",
        lambda i: f"{i['busiest_decade_count']:,} movies released",
    ),
]


def build_cards(df: pd.DataFrame, found: dict[str, Info | None]) -> list[Card]:
    """Turn the insights into ``(icon, title, headline, detail)`` card data."""
    cards: list[Card] = []
    for icon, title, source, headline, detail in SPECS:
        info = source(df) if callable(source) else found.get(source)
        cards.append((icon, title, str(headline(info)), str(detail(info))) if info else (icon, title, *NOT_AVAILABLE))
    return cards


def main() -> None:
    """Render the insights page."""
    data = get_app_data()
    df = get_filtered_df(data.clean)
    page_header("Insights", "Automatic findings for the movies selected in the sidebar.", "💡")
    require_data(df)

    with st.spinner("Generating insights..."):
        found = get_insights(df)
        cards = build_cards(df, found)

    for start in range(0, len(cards), 3):
        for column, card in zip(st.columns(3), cards[start : start + 3], strict=False):
            with column:
                insight_card(*card)

    min_movies = default_min_movies(df)
    left, right = st.columns(2)
    with left:
        render_chart(
            "Movies released per decade",
            "movies_per_decade",
            df,
            "Which decades dominate the dataset.",
            scope="insights",
        )
    with right:
        render_chart(
            "Average rating by genre",
            "avg_rating_by_genre",
            df,
            f"Genres with at least {min_movies} movies.",
            scope="insights",
            min_movies=min_movies,
        )

    with st.expander("Read the key takeaways as sentences"):
        for sentence in insights_engine.insights_to_sentences(found):
            st.markdown(f"- {sentence}")
    render_footer()


main()
