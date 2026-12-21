"""Central application settings (names, links, author details)."""

from __future__ import annotations

import streamlit as st

APP_NAME = "Movie Ratings Analysis"
APP_ICON = "🎬"
APP_TAGLINE = "Explore movie ratings, votes, genres and release trends in an interactive dashboard."

DATASET_NAME = "Vega Datasets · Movies"
DATASET_URL = "https://github.com/vega/vega-datasets"
DATASET_DESCRIPTION = (
    "A public collection of about 3,200 films with IMDb ratings and votes, genres, "
    "directors, runtimes, certificates and box-office figures."
)

# (name, purpose) pairs shown as technology badges.
TECH_STACK: list[tuple[str, str]] = [
    ("Python 3.12", "Language"),
    ("Streamlit", "Web app"),
    ("pandas", "Data wrangling"),
    ("NumPy", "Statistics"),
    ("Plotly", "Interactive charts"),
    ("Matplotlib", "Static figures"),
]

# Replace these values, or set an [author] table in Streamlit secrets
# (name, role, github, linkedin) to personalise the Home and About pages.
DEFAULT_AUTHOR: dict[str, str] = {
    "name": "Your Name",
    "role": "Data Science Intern",
    "github": "https://github.com/your-username",
    "linkedin": "https://www.linkedin.com/in/your-profile",
}


def load_author() -> dict[str, str]:
    """Return author details, preferring values from Streamlit secrets.

    Returns:
        Dictionary with ``name``, ``role``, ``github`` and ``linkedin``.
    """
    author = dict(DEFAULT_AUTHOR)
    try:
        # Touching st.secrets without a secrets file makes Streamlit draw an
        # error box, so only read it when a secrets file actually exists.
        if st.secrets.load_if_toml_exists() and "author" in st.secrets:
            author.update({key: str(value) for key, value in dict(st.secrets["author"]).items() if key in author})
    except Exception:  # noqa: BLE001 - secrets are optional
        pass
    return author
