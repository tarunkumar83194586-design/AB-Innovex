"""Movie Explorer page: pick a movie, see its full profile and browse the table."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_service import get_app_data
from utils.filters import get_filtered_df
from utils.helpers import (
    format_currency,
    format_number,
    format_rating,
    format_runtime,
    safe_filename,
    safe_percentage,
)
from utils.ui import page_header, render_data_table, render_download, render_footer, require_data

SHOWN_FIELDS = {
    "title",
    "release_year",
    "genre",
    "director",
    "rating",
    "votes",
    "runtime",
    "certificate",
    "gross",
    "overview",
}


def render_movie_profile(movie: pd.Series, full: pd.DataFrame) -> None:
    """Show every available detail about one movie."""
    rating = float(movie["rating"])
    beaten = safe_percentage((full["rating"] < rating).sum(), len(full), 0)
    rank = int((full["rating"] > rating).sum()) + 1

    with st.container(border=True):
        st.subheader(f"{movie['title']} ({int(movie['release_year'])})")
        director = movie.get("director", "Unknown")
        st.caption(f"🎭 {movie['genre']}  ·  🎬 Director: {director if pd.notna(director) else 'Unknown'}")

        metrics = st.columns(4)
        metrics[0].metric("Rating", format_rating(rating), delta=f"{rating - full['rating'].mean():+.1f} vs average")
        metrics[1].metric("Votes", format_number(movie["votes"]))
        metrics[2].metric("Runtime", format_runtime(movie.get("runtime")))
        metrics[3].metric("Certificate", str(movie.get("certificate", "N/A")))

        more = st.columns(3)
        more[0].metric("Gross revenue", format_currency(movie.get("gross")) if "gross" in movie.index else "N/A")
        more[1].metric("Rated higher than", f"{beaten:.0f}% of movies")
        more[2].metric("Rating rank", f"#{rank:,}", help=f"Out of {len(full):,} cleaned movies (ties share a rank).")

        overview = str(movie.get("overview", "") or "").strip()
        st.markdown("**Overview**")
        st.write(overview if overview else "No overview is available for this dataset.")

    extras = {
        key: movie[key]
        for key in movie.index
        if key not in SHOWN_FIELDS and pd.notna(movie[key]) and str(movie[key]).strip() not in ("", "Unknown")
    }
    if extras:
        with st.expander("More details from the dataset"):
            st.dataframe(
                pd.DataFrame(
                    {"Field": [k.replace("_", " ").title() for k in extras], "Value": [str(v) for v in extras.values()]}
                ),
                hide_index=True,
                use_container_width=True,
            )
    render_download(
        movie.to_frame().T,
        f"{safe_filename(movie['title'], 40, 'movie')}.csv",
        "Download this movie (CSV)",
        key="explorer_movie_download",
    )


def main() -> None:
    """Render the movie explorer page."""
    data = get_app_data()
    df = get_filtered_df(data.clean)
    page_header("Movie Explorer", "Search and filter movies in the sidebar, then open any movie's full profile.", "🔎")
    require_data(df)

    ordered = df.sort_values(["votes", "rating"], ascending=False)
    labels = {
        idx: f"{title} ({int(year)})"
        for idx, title, year in zip(ordered.index, ordered["title"], ordered["release_year"])
    }
    choice = st.selectbox(
        "Select a movie",
        options=list(ordered.index),
        format_func=labels.get,
        help="Sorted by number of votes. Click and type to search within the filtered movies.",
    )
    render_movie_profile(df.loc[choice], data.clean)

    st.subheader("All matching movies")
    render_data_table(df, key="explorer")
    render_footer()


main()
