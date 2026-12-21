"""Sidebar dataset filters shared by every page."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import streamlit as st

from utils import eda
from utils.helpers import dataframe_fingerprint, show_warning
from utils.logger import get_logger

logger = get_logger(__name__)

KEY_SEARCH = "flt_search"
KEY_GENRE = "flt_genre"
KEY_YEAR = "flt_year"
KEY_RATING = "flt_rating"
KEY_VOTES = "flt_votes"
KEY_RUNTIME = "flt_runtime"
KEY_RUNTIME_UNKNOWN = "flt_runtime_unknown"
KEY_CERTIFICATE = "flt_certificate"
KEY_DIRECTOR = "flt_director"

# Per-run values written by ``render_sidebar`` so pages never repeat the work.
STATE_FILTERED = "_flt_filtered"
STATE_ACTIVE = "_flt_active"
STATE_DEFAULTS = "_flt_defaults"

VOTE_STEPS: tuple[int, ...] = (0, 100, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000)


def get_filter_options(df: pd.DataFrame) -> dict[str, Any]:
    """Work out the available filter choices from the cleaned data (cached)."""
    return _cached_options(df, dataframe_fingerprint(df))


@st.cache_data(show_spinner=False)
def _cached_options(_df: pd.DataFrame, df_key: str) -> dict[str, Any]:
    """Compute filter options; ``df_key`` identifies the movies in ``_df``.

    Optional filters (runtime, certificate, director) are ``None`` when the
    dataset has no usable data for them.
    """
    df = _df
    max_votes = int(df["votes"].max())
    runtime_bounds = None
    if eda.has_column(df, "runtime"):
        low, high = int(math.floor(df["runtime"].min())), int(math.ceil(df["runtime"].max()))
        runtime_bounds = (low, high) if low < high else None

    certificates = None
    if eda.has_column(df, "certificate") and df["certificate"].nunique() > 1:
        certificates = sorted(df["certificate"].astype(str).unique().tolist())

    directors = None
    if eda.has_column(df, "director"):
        known = df.loc[df["director"].astype(str) != eda.UNKNOWN_LABEL, "director"].astype(str)
        directors = sorted(known.unique().tolist()) or None

    return {
        "genres": eda.unique_genres(df, exclude_unknown=False),
        "year_bounds": (int(df["release_year"].min()), int(df["release_year"].max())),
        "rating_bounds": (
            math.floor(float(df["rating"].min()) * 10) / 10,
            math.ceil(float(df["rating"].max()) * 10) / 10,
        ),
        "vote_steps": [v for v in VOTE_STEPS if v <= max_votes] or [0],
        "runtime_bounds": runtime_bounds,
        "certificates": certificates,
        "directors": directors,
    }


def default_criteria(options: dict[str, Any]) -> dict[str, Any]:
    """Return the default (no filtering) value of every active filter."""
    defaults: dict[str, Any] = {
        KEY_SEARCH: "",
        KEY_GENRE: [],
        KEY_YEAR: options["year_bounds"],
        KEY_RATING: options["rating_bounds"],
        KEY_VOTES: 0,
    }
    if options["runtime_bounds"]:
        defaults[KEY_RUNTIME] = options["runtime_bounds"]
        defaults[KEY_RUNTIME_UNKNOWN] = True
    if options["certificates"]:
        defaults[KEY_CERTIFICATE] = []
    if options["directors"]:
        defaults[KEY_DIRECTOR] = []
    return defaults


def current_criteria(defaults: dict[str, Any]) -> dict[str, Any]:
    """Read the current filter values from session state (defaults if unset)."""
    return {key: st.session_state.get(key, default) for key, default in defaults.items()}


def reset_filters(defaults: dict[str, Any] | None = None) -> None:
    """Callback that restores every filter to its default value.

    Args:
        defaults: Default values; when omitted the ones saved by the sidebar are used.
    """
    defaults = defaults if defaults is not None else st.session_state.get(STATE_DEFAULTS, {})
    for key, value in defaults.items():
        st.session_state[key] = list(value) if isinstance(value, list) else value


def apply_filters(df: pd.DataFrame, criteria: dict[str, Any]) -> pd.DataFrame:
    """Filter the cleaned DataFrame (cached).

    Args:
        df: Cleaned DataFrame.
        criteria: Filter values keyed by the ``KEY_*`` constants.

    Returns:
        The matching rows with a fresh index.
    """
    return _cached_apply(df, criteria, dataframe_fingerprint(df))


@st.cache_data(show_spinner=False, max_entries=256)
def _cached_apply(_df: pd.DataFrame, criteria: dict[str, Any], df_key: str) -> pd.DataFrame:
    """Apply the filters; ``df_key`` identifies the movies in ``_df``."""
    df = _df
    mask = pd.Series(True, index=df.index)

    query = str(criteria.get(KEY_SEARCH, "")).strip()
    if query:
        mask &= df["title"].str.contains(query, case=False, regex=False, na=False).astype(bool)

    selected_genres = set(criteria.get(KEY_GENRE, []))
    if selected_genres:
        parts = df["genre"].astype(str).str.split(", ")
        mask &= parts.apply(lambda genres: not selected_genres.isdisjoint(genres)).astype(bool)

    year_low, year_high = criteria[KEY_YEAR]
    mask &= df["release_year"].between(year_low, year_high).astype(bool)

    rating_low, rating_high = criteria[KEY_RATING]
    mask &= df["rating"].between(rating_low, rating_high)

    mask &= df["votes"] >= criteria.get(KEY_VOTES, 0)

    if KEY_RUNTIME in criteria and "runtime" in df.columns:
        low, high = criteria[KEY_RUNTIME]
        in_range = df["runtime"].between(low, high)
        mask &= in_range | (df["runtime"].isna() & bool(criteria.get(KEY_RUNTIME_UNKNOWN, True)))

    if criteria.get(KEY_CERTIFICATE) and "certificate" in df.columns:
        mask &= df["certificate"].astype(str).isin(criteria[KEY_CERTIFICATE])

    if criteria.get(KEY_DIRECTOR) and "director" in df.columns:
        mask &= df["director"].astype(str).isin(criteria[KEY_DIRECTOR])

    result = df[mask].reset_index(drop=True)
    logger.info("Filtering applied: %d of %d movies match", len(result), len(df))
    return result


def get_filtered_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` filtered by the current sidebar values (pages call this).

    The sidebar stores its result for the current run, so this normally just
    returns it; otherwise the filters are applied now.
    """
    stored = st.session_state.get(STATE_FILTERED)
    if stored is not None:
        return stored
    defaults = default_criteria(get_filter_options(df))
    return apply_filters(df, current_criteria(defaults))


def filters_active(df: pd.DataFrame) -> bool:
    """Return True if any sidebar filter differs from its default."""
    stored = st.session_state.get(STATE_ACTIVE)
    if stored is not None:
        return bool(stored)
    defaults = default_criteria(get_filter_options(df))
    return current_criteria(defaults) != defaults


def _range_slider(label: str, bounds: tuple[Any, Any], key: str, step: Any = 1, help_text: str = "") -> None:
    """Draw a range slider unless the bounds are identical."""
    low, high = bounds
    if low >= high:
        st.caption(f"{label}: all movies share the value {low}.")
        return
    st.slider(label, low, high, step=step, key=key, help=help_text or None)


def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    """Draw the filter sidebar and return the filtered DataFrame.

    Args:
        df: Cleaned DataFrame.

    Returns:
        The rows that match every active filter.
    """
    df_key = dataframe_fingerprint(df)
    options = _cached_options(df, df_key)
    defaults = default_criteria(options)
    st.session_state[STATE_DEFAULTS] = defaults
    for key, value in defaults.items():
        st.session_state.setdefault(key, list(value) if isinstance(value, list) else value)

    with st.sidebar:
        st.divider()
        st.markdown("### 🎚️ Dataset Filters")
        summary_slot = st.container()

        st.text_input(
            "Movie search",
            key=KEY_SEARCH,
            placeholder="e.g. Godfather",
            help="Show only movies whose title contains this text.",
        )
        st.multiselect(
            "Genre",
            options["genres"],
            key=KEY_GENRE,
            placeholder="All genres",
            help="Pick one or more genres. Leave empty to include all.",
        )
        _range_slider("Release year", options["year_bounds"], KEY_YEAR)
        _range_slider("Rating range", options["rating_bounds"], KEY_RATING, step=0.1)
        st.select_slider(
            "Minimum votes",
            options=options["vote_steps"],
            key=KEY_VOTES,
            format_func=lambda votes: f"{votes:,}",
            help="Hide movies with fewer IMDb votes than this.",
        )

        if options["runtime_bounds"] or options["certificates"] or options["directors"]:
            with st.expander("More filters"):
                if options["runtime_bounds"]:
                    _range_slider("Runtime (minutes)", options["runtime_bounds"], KEY_RUNTIME)
                    st.checkbox("Include movies with unknown runtime", key=KEY_RUNTIME_UNKNOWN)
                if options["certificates"]:
                    st.multiselect(
                        "Certificate", options["certificates"], key=KEY_CERTIFICATE, placeholder="All certificates"
                    )
                if options["directors"]:
                    st.multiselect("Director", options["directors"], key=KEY_DIRECTOR, placeholder="All directors")

        st.button(
            "↺ Reset filters",
            on_click=reset_filters,
            args=(defaults,),
            use_container_width=True,
            help="Restore all filters to their defaults.",
        )

    criteria = current_criteria(defaults)
    filtered = _cached_apply(df, criteria, df_key)
    st.session_state[STATE_FILTERED] = filtered
    st.session_state[STATE_ACTIVE] = criteria != defaults
    with summary_slot:
        st.metric("Movies matching filters", f"{len(filtered):,}", help=f"Out of {len(df):,} cleaned movies.")
        if filtered.empty:
            show_warning("No movies match. Try resetting the filters.")
        else:
            st.caption(f"Showing {len(filtered):,} of {len(df):,} movies. Filters apply to every page.")
    return filtered
