"""Movie Ratings Analysis - multi-page Streamlit application (entry point).

This file configures the app, draws the shared sidebar (navigation and
dataset filters) and runs the selected page from the ``pages/`` folder.
"""

from __future__ import annotations

import os

import streamlit as st

from utils.config import APP_ICON, APP_NAME
from utils.data_service import get_app_data
from utils.filters import render_sidebar
from utils.helpers import get_asset_path
from utils.ui import inject_css


def build_pages() -> list[st.Page]:
    """Return the app's pages in navigation order."""
    return [
        st.Page("pages/home.py", title="Home", icon="🏠", default=True),
        st.Page("pages/dashboard.py", title="Dashboard", icon="📊"),
        st.Page("pages/eda_report.py", title="EDA Report", icon="🧪"),
        st.Page("pages/movie_explorer.py", title="Movie Explorer", icon="🔎"),
        st.Page("pages/insights_page.py", title="Insights", icon="💡"),
        st.Page("pages/about.py", title="About", icon="ℹ️"),
    ]


def main() -> None:
    """Configure the app, draw the sidebar and run the selected page."""
    os.environ.setdefault("MPLBACKEND", "Agg")  # headless Matplotlib backend for servers
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    logo_path = get_asset_path("logo.png")
    if logo_path.is_file():
        st.logo(str(logo_path), size="large")

    navigation = st.navigation(build_pages())
    data = get_app_data()  # shows a friendly error and stops if loading fails
    render_sidebar(data.clean)
    navigation.run()


if __name__ == "__main__":
    main()
