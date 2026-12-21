"""Shared Streamlit UI components used by every page."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from io import BytesIO
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from utils import eda
from utils.config import APP_ICON, APP_NAME, TECH_STACK
from utils.filters import reset_filters
from utils.helpers import (
    dataframe_fingerprint,
    get_current_year,
    load_css,
    render_page_title,
    show_info,
    show_warning,
)
from utils.logger import get_logger

if TYPE_CHECKING:
    from plotly.graph_objects import Figure

logger = get_logger(__name__)

CUSTOM_CSS = """
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
.page-title {font-size: 2.2rem; font-weight: 800; margin-bottom: 0.2rem;}
.page-subtitle {color: #B4B9C6; font-size: 1.05rem; margin-bottom: 1.2rem;}
.hero {
    background: linear-gradient(135deg, #1A1D26 0%, #2A1218 100%);
    border: 1px solid #2E3140; border-radius: 16px;
    padding: 1.8rem 2rem; margin-bottom: 1.2rem;
}
.hero h2 {margin: 0 0 0.5rem 0; font-size: 2rem;}
.hero p {color: #D0D3DD; margin: 0; font-size: 1.05rem;}
.badge {
    display: inline-block; padding: 0.25rem 0.8rem; margin: 0 0.4rem 0.5rem 0;
    border-radius: 999px; border: 1px solid #3A3F52; background: #1A1D26;
    color: #E6E8EF; font-size: 0.85rem;
}
.footer {
    text-align: center; color: #9AA0B0; font-size: 0.85rem;
    border-top: 1px solid #2E3140; margin-top: 3rem; padding-top: 1rem;
}
#MainMenu, footer {visibility: hidden;}
"""

# Chart names -> function names. Modules are imported lazily so that pages
# which draw no charts (Home, About) start without loading Plotly/Matplotlib.
CHART_BUILDERS: dict[str, str] = {
    "rating_distribution": "create_rating_distribution",
    "votes_distribution": "create_votes_distribution",
    "top_rated": "create_top_rated_movies",
    "votes_scatter": "create_votes_scatter",
    "genre_distribution": "create_genre_distribution",
    "avg_rating_by_genre": "create_avg_rating_by_genre",
    "popular_genres": "create_most_popular_genres",
    "genre_comparison": "create_genre_comparison",
    "movies_by_year": "create_movies_by_year",
    "runtime_distribution": "create_runtime_distribution",
    "top_directors": "create_top_directors",
    "correlation": "create_correlation_heatmap",
    "movies_per_decade": "create_movies_per_decade",
}

# Matplotlib figure labels (EDA page) -> function names in utils/mpl_charts.py.
MPL_BUILDERS: dict[str, str] = {
    "Rating histogram": "plot_rating_histogram",
    "Movies per genre": "plot_genre_bar",
    "Movies per year": "plot_movies_per_year",
    "Votes distribution": "plot_votes_distribution",
    "Runtime distribution": "plot_runtime_distribution",
    "Certificates": "plot_certificate_pie",
}

# The page header is shared with Phase 1's helper to avoid duplicate code.
page_header = render_page_title


def _resolve(module_name: str, function_name: str) -> Callable[..., Any]:
    """Import ``module_name`` on first use and return one of its functions."""
    return getattr(importlib.import_module(module_name), function_name)


def inject_css() -> None:
    """Inject the lightweight global CSS."""
    load_css(CUSTOM_CSS)


def default_min_movies(df: pd.DataFrame) -> int:
    """Smallest genre size used in genre charts (relaxed for small selections)."""
    return 5 if len(df) >= 500 else 1


def badge_row(labels: list[str] | None = None) -> None:
    """Render technology badges (defaults to the project's tech stack)."""
    items = labels or [name for name, _ in TECH_STACK]
    badges = "".join(f"<span class='badge' role='listitem'>{item}</span>" for item in items)
    st.markdown(f"<div role='list' aria-label='Technologies used'>{badges}</div>", unsafe_allow_html=True)


def render_footer() -> None:
    """Render the page footer."""
    st.markdown(
        f"<div class='footer' role='contentinfo'>{APP_ICON} {APP_NAME} · © {get_current_year()} · "
        "Built with Streamlit</div>",
        unsafe_allow_html=True,
    )


def require_data(df: pd.DataFrame) -> None:
    """Stop the page with a friendly empty state when the filtered data is empty."""
    if df.empty:
        show_warning("No movies match the current filters.")
        st.caption("Widen the filters in the sidebar, or reset them to see every movie again.")
        st.button("↺ Reset all filters", on_click=reset_filters, key="empty_state_reset")
        render_footer()
        st.stop()


def kpi_card(
    label: str,
    value: str,
    caption: str = "",
    delta: str | None = None,
    help_text: str | None = None,
) -> None:
    """Render one KPI card (a bordered native metric)."""
    with st.container(border=True):
        st.metric(label, value, delta=delta, help=help_text)
        st.caption(caption or "\u00a0")


def insight_card(icon: str, title: str, headline: str, detail: str = "") -> None:
    """Render an insight as a bordered card."""
    with st.container(border=True):
        st.caption(f"{icon} {title.upper()}")
        st.markdown(f"### {headline}")
        st.caption(detail or "\u00a0")


# --------------------------------------------------------------------------- #
# Cached rendering helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=128)
def build_figure(name: str, _df: pd.DataFrame, df_key: str, params: dict[str, Any] | None = None) -> Figure:
    """Build (and cache) a Plotly figure by chart name.

    Args:
        name: Key in :data:`CHART_BUILDERS`.
        _df: Data to plot (not hashed; ``df_key`` identifies it).
        df_key: Fingerprint of ``_df`` from :func:`dataframe_fingerprint`.
        params: Extra arguments for the chart function.
    """
    figure = _resolve("utils.plotly_charts", CHART_BUILDERS[name])(_df, **(params or {}))
    logger.info("Chart generated: %s (%d movies)", name, len(_df))
    return figure


@st.cache_data(show_spinner=False, max_entries=32)
def render_mpl_png(name: str, _df: pd.DataFrame, df_key: str) -> bytes:
    """Render (and cache) a Matplotlib figure as PNG bytes."""
    import matplotlib.pyplot as plt  # lazy: only the EDA page needs Matplotlib

    figure = _resolve("utils.mpl_charts", MPL_BUILDERS[name])(_df)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    logger.info("Figure rendered: %s (%d movies)", name, len(_df))
    return buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=32)
def _csv_bytes(_df: pd.DataFrame, df_key: str) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes; ``df_key`` identifies the data."""
    return _df.to_csv(index=False).encode("utf-8")


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes (cached)."""
    return _csv_bytes(df, dataframe_fingerprint(df))


def render_chart(
    title: str, name: str, df: pd.DataFrame, caption: str = "", scope: str = "page", **params: Any
) -> None:
    """Show one Plotly chart with friendly handling of missing data.

    Args:
        title: Heading displayed above the chart (also describes it to screen readers).
        name: Key in :data:`CHART_BUILDERS`.
        df: Data to plot.
        caption: Short description under the heading.
        scope: Unique prefix so the same chart can appear on several pages.
        **params: Extra arguments for the chart function.
    """
    st.subheader(title)
    if caption:
        st.caption(caption)
    try:
        figure = build_figure(name, df, dataframe_fingerprint(df), params or None)
    except eda.EDAError as error:
        logger.info("Chart '%s' not available: %s", name, error)
        show_info(f"This chart can't be shown for the current data. {error}")
        return
    except ValueError as error:
        logger.info("Chart '%s' has invalid settings: %s", name, error)
        show_info(f"This chart can't be shown for the current settings. {error}")
        return
    except Exception:  # noqa: BLE001 - never crash the page on a chart
        logger.exception("Chart '%s' failed", name)
        show_warning("This chart could not be displayed. Please try different filters.")
        return

    
    st.plotly_chart(
        figure,
        use_container_width=True,
        theme=None,
        key=f"{scope}_{name}",
        config={"displaylogo": False},
    )


def render_download(df: pd.DataFrame, filename: str, label: str, key: str) -> None:
    """Render a CSV download button."""
    st.download_button(label, data=to_csv_bytes(df), file_name=filename, mime="text/csv", key=key, icon="⬇️")


def _display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select and prepare the columns shown in the data table."""
    wanted = ("title", "release_year", "genre", "director", "rating", "votes", "runtime", "certificate", "gross")
    display = df[[c for c in wanted if c in df.columns]].copy()
    display["release_year"] = display["release_year"].astype("int64")
    return display


def _column_config(columns: list[str]) -> dict[str, Any]:
    """Nice labels and number formats for the data table."""
    config: dict[str, Any] = {
        "title": st.column_config.TextColumn("Title", width="large"),
        "release_year": st.column_config.NumberColumn("Year", format="%d"),
        "genre": st.column_config.TextColumn("Genre"),
        "director": st.column_config.TextColumn("Director"),
        "rating": st.column_config.ProgressColumn("Rating", min_value=0, max_value=10, format="%.1f"),
        "votes": st.column_config.NumberColumn("Votes", format="%d"),
        "runtime": st.column_config.NumberColumn("Runtime (min)", format="%d"),
        "certificate": st.column_config.TextColumn("Certificate"),
        "gross": st.column_config.NumberColumn("Gross ($)", format="$%d"),
    }
    return {key: value for key, value in config.items() if key in columns}


def render_data_table(df: pd.DataFrame, key: str, filename: str = "movies_filtered.csv", height: int = 440) -> None:
    """Show a sortable, scrollable table with a CSV download button.

    Args:
        df: Filtered DataFrame.
        key: Unique widget key prefix.
        filename: Name of the downloaded CSV file.
        height: Table height in pixels.
    """
    display = _display_frame(df)
    st.caption(
        f"{len(display):,} movies · click a column header to sort · use the 🔍 icon in the table toolbar to search."
    )
    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=height,
        column_config=_column_config(list(display.columns)),
        key=f"{key}_table",
    )
    render_download(df, filename, "Download filtered data (CSV)", key=f"{key}_download")
