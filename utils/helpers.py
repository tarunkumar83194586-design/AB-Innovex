"""General helper functions shared across the application."""

from __future__ import annotations

import re
import zlib
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_SUFFIX_MULTIPLIERS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def _is_missing(value: object) -> bool:
    """Return True for None, NaN and pandas NA values."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def format_large_number(value: float | int | None) -> str:
    """Format a number into a compact, human-readable string.

    Examples:
        1_250 -> "1.25K", 3_400_000 -> "3.4M", 2_100_000_000 -> "2.1B"

    Args:
        value: The number to format.

    Returns:
        A compact string, or "N/A" when the value is missing.
    """
    if _is_missing(value):
        return "N/A"

    number = float(value)
    sign = "-" if number < 0 else ""
    number = abs(number)

    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if number >= threshold:
            return f"{sign}{number / threshold:.2f}".rstrip("0").rstrip(".") + suffix
    return f"{sign}{number:,.0f}"


def render_page_title(title: str, subtitle: str = "", icon: str = "") -> None:
    """Render a consistently styled page title with an optional subtitle.

    Args:
        title: Main heading text.
        subtitle: Optional descriptive text under the heading.
        icon: Optional emoji shown before the title.
    """
    heading = f"{icon} {title}".strip()
    st.markdown(f"<h1 class='page-title'>{heading}</h1>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<p class='page-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


def show_success(message: str) -> None:
    """Display a success message."""
    st.success(message, icon="✅")


def show_warning(message: str) -> None:
    """Display a warning message."""
    st.warning(message, icon="⚠️")


def show_error(message: str) -> None:
    """Display an error message."""
    st.error(message, icon="🚫")


def show_info(message: str) -> None:
    """Display an informational message."""
    st.info(message, icon="ℹ️")


def get_current_year() -> int:
    """Return the current calendar year."""
    return date.today().year


def get_timestamp(fmt: str = "%d %b %Y, %H:%M") -> str:
    """Return the current local time as a formatted string."""
    return datetime.now().strftime(fmt)


def decade_from_year(year: int) -> int:
    """Return the decade a year belongs to (e.g. 1997 -> 1990)."""
    return (int(year) // 10) * 10


def get_asset_path(filename: str) -> Path:
    """Build an absolute path to a file inside the ``assets`` folder."""
    return PROJECT_ROOT / "assets" / filename


def load_css(css: str) -> None:
    """Inject custom CSS into the Streamlit page."""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Formatting utilities (Phase 2)
# --------------------------------------------------------------------------- #
def format_number(value: float | int | None, decimals: int = 0) -> str:
    """Format a number with thousands separators (e.g. 1234567 -> "1,234,567").

    Args:
        value: Number to format.
        decimals: Digits after the decimal point.

    Returns:
        The formatted number, or "N/A" when missing.
    """
    if _is_missing(value):
        return "N/A"
    return f"{float(value):,.{max(int(decimals), 0)}f}"


def format_rating(value: float | None, max_rating: float = 10, decimals: int = 1, show_scale: bool = True) -> str:
    """Format a rating such as 7.46 -> "7.5/10".

    Args:
        value: Rating value.
        max_rating: Top of the rating scale.
        decimals: Digits after the decimal point.
        show_scale: Append "/max_rating" when True.

    Returns:
        The formatted rating, or "N/A" when missing.
    """
    if _is_missing(value):
        return "N/A"
    text = f"{float(value):.{max(int(decimals), 0)}f}"
    return f"{text}/{max_rating:g}" if show_scale else text


def format_currency(value: float | None, symbol: str = "$", compact: bool = True) -> str:
    """Format money, e.g. 2_500_000 -> "$2.5M" (compact) or "$2,500,000".

    Args:
        value: Amount of money.
        symbol: Currency symbol.
        compact: Use K/M/B suffixes for large amounts.

    Returns:
        The formatted amount, or "N/A" when missing.
    """
    if _is_missing(value):
        return "N/A"
    amount = float(value)
    sign = "-" if amount < 0 else ""
    body = format_large_number(abs(amount)) if compact else f"{abs(amount):,.0f}"
    return f"{sign}{symbol}{body}"


def format_runtime(minutes: float | None) -> str:
    """Format minutes as hours and minutes, e.g. 135 -> "2h 15m".

    Args:
        minutes: Runtime in minutes.

    Returns:
        The formatted runtime, or "N/A" when missing or negative.
    """
    if _is_missing(minutes) or float(minutes) < 0:
        return "N/A"
    total = int(round(float(minutes)))
    hours, mins = divmod(total, 60)
    if hours == 0:
        return f"{mins}m"
    return f"{hours}h {mins:02d}m" if mins else f"{hours}h"


def parse_large_number(text: str | float | int) -> float:
    """Convert compact strings such as "1.5M" or "2,300" to plain numbers.

    Args:
        text: A number or a string with an optional K/M/B/T suffix.

    Returns:
        The numeric value.

    Raises:
        ValueError: If the text cannot be interpreted as a number.
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    if not isinstance(text, str):
        raise ValueError(f"Cannot convert {type(text).__name__} to a number.")

    cleaned = text.strip().replace(",", "").replace("$", "")
    suffix = cleaned[-1:].upper()
    multiplier = _SUFFIX_MULTIPLIERS.get(suffix, 1.0)
    number_part = cleaned[:-1] if suffix in _SUFFIX_MULTIPLIERS else cleaned
    try:
        return float(number_part) * multiplier
    except ValueError as exc:
        raise ValueError(f"Cannot convert '{text}' to a number.") from exc


def safe_percentage(part: float | None, total: float | None, decimals: int = 1) -> float:
    """Return ``part / total * 100`` without ever dividing by zero.

    Args:
        part: Numerator.
        total: Denominator.
        decimals: Digits to round to.

    Returns:
        The percentage, or 0.0 when the total is zero or either value is missing.
    """
    if _is_missing(part) or _is_missing(total) or float(total) == 0:
        return 0.0
    return round(float(part) / float(total) * 100, decimals)


def format_percentage(value: float | None, decimals: int = 1) -> str:
    """Format a percentage value, e.g. 12.345 -> "12.3%"."""
    if _is_missing(value):
        return "N/A"
    return f"{float(value):.{max(int(decimals), 0)}f}%"


# --------------------------------------------------------------------------- #
# General utilities (Phase 4)
# --------------------------------------------------------------------------- #
def safe_filename(text: str, max_length: int = 60, default: str = "download") -> str:
    """Turn any text into a file name that is valid on every operating system.

    Example: ``"Alien/Predator: Requiem"`` becomes ``"Alien_Predator_Requiem"``.

    Args:
        text: Original text, such as a movie title.
        max_length: Maximum length of the result.
        default: Value returned when nothing usable is left.

    Returns:
        A safe file name stem without extension.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")
    return cleaned[: max(int(max_length), 1)].rstrip("._-") or default


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a cheap identifier for the movies contained in a DataFrame.

    Streamlit hashes every column of a DataFrame to build cache keys, which is
    slow. This fingerprint hashes only the identifying columns plus the column
    names, so cached functions can ignore the DataFrame itself and use this value.

    Args:
        df: DataFrame, typically the cleaned or a filtered movie table.

    Returns:
        A short string such as ``"263-3141592653-81723481723"``.
    """
    layout = zlib.crc32(",".join(map(str, df.columns)).encode())  # same movies, different columns => new key
    identity = [c for c in ("title", "release_year", "rating", "votes") if c in df.columns]
    if df.empty or not identity:
        return f"{len(df)}-{layout}-0"
    hashed = pd.util.hash_pandas_object(df[identity], index=False)
    return f"{len(df)}-{layout}-{int(hashed.sum()) % (2**62)}"
