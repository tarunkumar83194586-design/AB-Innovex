"""Cached data access for the Streamlit app."""

from __future__ import annotations

from typing import Any, NamedTuple

import pandas as pd
import streamlit as st

from utils import insights as insights_engine
from utils.helpers import dataframe_fingerprint, show_error
from utils.loader import DataLoadError, dataset_signature, get_dataframe
from utils.logger import get_logger
from utils.preprocessing import DATASET_MAX_RELEASE_YEAR, PreprocessingError, clean_dataset

logger = get_logger(__name__)


class AppData(NamedTuple):
    """Everything the pages need from the dataset."""

    clean: pd.DataFrame
    report: dict[str, Any]
    raw_shape: tuple[int, int]


@st.cache_resource(show_spinner="Loading and cleaning the dataset...")
def load_clean_data(signature: tuple[int, int] | None) -> AppData:
    """Load ``data/movies.csv`` and clean it (shared, read-only, cached).

    The DataFrame is stored with ``st.cache_resource`` because it is large
    relative to everything else, never modified, and identical for every user,
    so one shared copy avoids pickling and duplicating it on every rerun.

    Args:
        signature: ``(modified_time, size)`` of the CSV; part of the cache key
            so the data reloads when the file changes.

    Returns:
        The cleaned DataFrame, the cleaning report and the raw shape.

    Raises:
        DataLoadError: If the dataset is missing, empty or malformed.
        PreprocessingError: If the dataset cannot be cleaned.
    """
    raw = get_dataframe()
    clean, report = clean_dataset(raw, DATASET_MAX_RELEASE_YEAR)
    return AppData(clean=clean, report=report, raw_shape=(int(raw.shape[0]), int(raw.shape[1])))


@st.cache_data(show_spinner="Loading the raw dataset...")
def load_raw_data(signature: tuple[int, int] | None) -> pd.DataFrame:
    """Load the raw CSV for the "Raw vs Cleaned" comparison (cached)."""
    return get_dataframe()


def get_app_data() -> AppData:
    """Return the app data, or show a friendly error and stop the page.

    Returns:
        The cached :class:`AppData`.
    """
    try:
        return load_clean_data(dataset_signature())
    except DataLoadError as error:
        show_error(f"The dataset could not be loaded. {error}")
    except PreprocessingError as error:
        logger.error("Dataset could not be cleaned: %s", error)
        show_error(f"The dataset could not be prepared. {error}")
    except Exception as error:  # noqa: BLE001 - keep the app friendly
        logger.exception("Unexpected error while loading the dataset")
        show_error(f"An unexpected error occurred while loading the data: {error}")
    st.info("Check that `data/movies.csv` exists and is a valid movie dataset, then reload the page.", icon="ℹ️")
    st.stop()


def get_raw_data() -> pd.DataFrame:
    """Return the raw DataFrame, or show a friendly error and stop the page."""
    try:
        return load_raw_data(dataset_signature())
    except DataLoadError as error:
        show_error(f"The raw dataset could not be loaded. {error}")
        st.stop()


@st.cache_data(show_spinner=False)
def _cached_insights(_df: pd.DataFrame, df_key: str) -> dict[str, dict[str, Any] | None]:
    """Compute insights; ``df_key`` identifies the movies in ``_df``."""
    return insights_engine.generate_insights(_df)


def get_insights(df: pd.DataFrame) -> dict[str, dict[str, Any] | None]:
    """Compute the insights for a (filtered) DataFrame (cached)."""
    return _cached_insights(df, dataframe_fingerprint(df))
