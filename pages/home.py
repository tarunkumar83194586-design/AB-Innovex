"""Home page: landing page with project overview and quick statistics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import eda
from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    DATASET_DESCRIPTION,
    DATASET_NAME,
    DATASET_URL,
    TECH_STACK,
    load_author,
)
from utils.data_service import get_app_data
from utils.helpers import show_success
from utils.preprocessing import STANDARD_COLUMNS
from utils.ui import badge_row, kpi_card, render_footer

FEATURES: list[tuple[str, str, str]] = [
    ("📊", "Interactive dashboard", "KPI cards and 12 interactive Plotly charts that react to every filter."),
    ("🧪", "Transparent EDA report", "Cleaning report, data types, missing values and raw-vs-cleaned comparison."),
    ("🔎", "Movie explorer", "Search the catalogue, open a movie's full profile and download the data."),
    ("💡", "Automatic insights", "Top genres, directors, decades and more, summarised as simple cards."),
]

NAV_LINKS: list[tuple[str, str, str]] = [
    ("pages/dashboard.py", "Dashboard", "📊"),
    ("pages/eda_report.py", "EDA Report", "🧪"),
    ("pages/movie_explorer.py", "Movie Explorer", "🔎"),
    ("pages/insights_page.py", "Insights", "💡"),
]


def main() -> None:
    """Render the home page."""
    data = get_app_data()
    df: pd.DataFrame = data.clean

    st.markdown(
        f'<section class="hero" aria-label="Project overview"><h2>🎬 {APP_NAME}</h2><p>{APP_TAGLINE}</p></section>',
        unsafe_allow_html=True,
    )
    badge_row([f"{name} · {purpose}" for name, purpose in TECH_STACK])
    show_success(f"Dataset ready: {len(df):,} cleaned movies loaded.")

    st.subheader("Quick statistics")
    st.caption("Based on the full cleaned dataset. Sidebar filters apply to the other pages.")
    stats = [
        ("Movies", f"{len(df):,}", "after cleaning"),
        ("Average rating", f"{eda.average_rating(df):.2f} / 10", "IMDb scale"),
        ("Genres", f"{len(eda.unique_genres(df))}", "distinct genres"),
        ("Years covered", f"{int(df['release_year'].min())}–{int(df['release_year'].max())}", "release years"),
    ]
    for column, (label, value, caption) in zip(st.columns(4), stats, strict=True):
        with column:
            kpi_card(label, value, caption)

    st.subheader("Explore the app")
    for column, (path, label, icon) in zip(st.columns(len(NAV_LINKS)), NAV_LINKS, strict=True):
        with column:
            st.page_link(path, label=label, icon=icon, use_container_width=True)

    st.subheader("Features")
    for column, (icon, title, text) in zip(st.columns(len(FEATURES)), FEATURES, strict=True):
        with column, st.container(border=True):
            st.markdown(f"#### {icon} {title}")
            st.write(text)

    st.subheader("Dataset information")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Source:** [{DATASET_NAME}]({DATASET_URL})")
        st.write(DATASET_DESCRIPTION)
        st.markdown(
            f"- **Raw records:** {data.raw_shape[0]:,}\n"
            f"- **After cleaning:** {len(df):,} movies\n"
            f"- **Original columns:** {data.raw_shape[1]}\n"
            f"- **Median votes per movie:** {df['votes'].median():,.0f}"
        )
    with right:
        availability = pd.DataFrame(
            {
                "Field": [c.replace("_", " ").title() for c in STANDARD_COLUMNS],
                "Status": ["✅ Available" if eda.has_column(df, c) else "— Not in dataset" for c in STANDARD_COLUMNS],
            }
        )
        st.dataframe(availability, hide_index=True, use_container_width=True, height=250)

    author = load_author()
    st.subheader("Author")
    with st.container(border=True):
        st.markdown(f"**{author['name']}** · {author['role']}")
        st.markdown(f"[GitHub]({author['github']}) · [LinkedIn]({author['linkedin']})")

    render_footer()


main()
