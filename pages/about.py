"""About page: project background, workflow, tech stack and credits."""

from __future__ import annotations

import streamlit as st

from utils.config import APP_NAME, DATASET_DESCRIPTION, DATASET_NAME, DATASET_URL, TECH_STACK, load_author
from utils.ui import badge_row, page_header, render_footer

WORKFLOW: list[tuple[str, str]] = [
    ("1 · Load", "`utils/loader.py` reads `data/movies.csv` with friendly errors for missing or invalid files."),
    (
        "2 · Clean",
        "`utils/preprocessing.py` standardizes columns, fixes types and years, removes duplicates "
        "and impossible values, and builds a cleaning report.",
    ),
    ("3 · Analyse", "`utils/eda.py` and `utils/insights.py` compute statistics with pandas and NumPy."),
    ("4 · Visualise", "`utils/plotly_charts.py` and `utils/mpl_charts.py` create interactive and static charts."),
    ("5 · Present", "The Streamlit pages combine filters, KPI cards, charts, tables and downloads."),
]


def main() -> None:
    """Render the about page."""
    page_header("About", f"Background, method and credits for {APP_NAME}.", "ℹ️")

    st.subheader("Project")
    st.write(
        "This project was built for a Data Science internship (45 Days · Task 1 · Movie Ratings Analysis). "
        "It explores a public movie dataset and presents the results as an interactive dashboard."
    )

    st.subheader("Project workflow")
    for title, text in WORKFLOW:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)

    st.subheader("Technology")
    badge_row([f"{name} · {purpose}" for name, purpose in TECH_STACK])

    st.subheader("Dataset")
    st.markdown(f"[{DATASET_NAME}]({DATASET_URL}) — {DATASET_DESCRIPTION}")
    st.caption(
        "Data note: the source stores some old films with the wrong century (for example 2027 instead of 1927). "
        "The cleaning pipeline repairs these and reports how many it fixed."
    )

    st.subheader("How to use the dashboard")
    st.markdown(
        "- Use the **sidebar filters** to narrow the movies; every page updates instantly.\n"
        "- Open **Dashboard** for KPIs and charts, **EDA Report** for data quality, **Movie Explorer** for "
        "individual movies and **Insights** for automatic findings.\n"
        "- Download the filtered data as CSV from the Dashboard or Movie Explorer."
    )

    author = load_author()
    st.subheader("Author")
    with st.container(border=True):
        st.markdown(f"**{author['name']}** · {author['role']}")
        st.markdown(f"[GitHub]({author['github']}) · [LinkedIn]({author['linkedin']})")
    render_footer()


main()
