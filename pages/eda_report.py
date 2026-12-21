"""EDA Report page: dataset structure, statistics, cleaning report and figures."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils import eda
from utils.data_service import get_app_data, get_raw_data
from utils.filters import get_filtered_df
from utils.helpers import dataframe_fingerprint, format_number
from utils.ui import MPL_BUILDERS, kpi_card, page_header, render_footer, render_mpl_png, require_data

SECTIONS = ["Overview", "Statistics", "Cleaning Report", "Raw vs Cleaned", "Matplotlib Figures"]


def dict_to_frame(values: dict[str, Any], key_label: str, value_label: str) -> pd.DataFrame:
    """Turn a small dictionary into a two-column DataFrame."""
    return pd.DataFrame({key_label: list(values.keys()), value_label: [str(v) for v in values.values()]})


def render_overview(df: pd.DataFrame) -> None:
    """Shape, memory usage, column names, data types and missing values."""
    rows, columns = eda.dataset_shape(df)
    items = [("Rows", f"{rows:,}"), ("Columns", f"{columns}"), ("Memory usage", f"{eda.memory_usage_mb(df):.2f} MB")]
    for column, (label, value) in zip(st.columns(3), items, strict=True):
        with column:
            kpi_card(label, value)

    st.subheader("Column names, data types and missing values")
    dtypes = eda.data_types(df)
    missing = eda.missing_values(df)
    schema = pd.DataFrame(
        {
            "Column": list(dtypes.keys()),
            "Data type": list(dtypes.values()),
            "Missing values": [int(missing.loc[c, "missing_count"]) for c in dtypes],
            "Missing %": [float(missing.loc[c, "missing_percent"]) for c in dtypes],
            "Unique values": [int(df[c].nunique()) for c in dtypes],
        }
    )
    st.dataframe(
        schema,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.1f%%")
        },
    )
    st.caption("Runtime and gross are left empty when unknown rather than guessed.")


def render_statistics(df: pd.DataFrame) -> None:
    """Pandas summary statistics and NumPy statistics."""
    st.subheader("Summary statistics (pandas)")
    st.dataframe(eda.summary_statistics(df), use_container_width=True)

    st.subheader("Detailed statistics (NumPy)")
    stat_functions = {
        "Rating": eda.rating_statistics,
        "Votes": eda.votes_statistics,
        "Runtime (min)": eda.runtime_statistics,
    }
    table: dict[str, dict[str, Any]] = {}
    for label, function in stat_functions.items():
        try:
            stats = function(df)
        except eda.EDAError:
            continue
        flat = {k: v for k, v in stats.items() if k != "percentiles"}
        flat.update(stats["percentiles"])
        table[label] = flat
    if table:
        st.dataframe(pd.DataFrame(table), use_container_width=True)
        st.caption("Standard deviation and variance use the sample formula (ddof = 1).")
    else:
        st.info("No numeric columns are available for detailed statistics.")


def render_cleaning_report(report: dict[str, Any]) -> None:
    """Show the cleaning report returned by the preprocessing pipeline."""
    st.caption("This report always describes the full dataset, regardless of sidebar filters.")
    items = [
        ("Rows before", report["rows_before"]),
        ("Rows after", report["rows_after"]),
        ("Rows removed", report["rows_removed"]),
        ("Duplicates removed", report["duplicate_rows_removed"]),
        ("Missing values fixed", report["total_missing_values_fixed"]),
    ]
    for column, (label, value) in zip(st.columns(5), items, strict=True):
        with column:
            kpi_card(label, format_number(value))

    sections = [
        ("Rows removed because a key value was missing", report["rows_removed_missing_required"], "Column", "Rows"),
        ("Missing values filled", report["missing_values_fixed"], "Column", "Values filled"),
        ("Invalid values replaced", report["invalid_values_fixed"], "Column", "Values replaced"),
        ("Missing values left as-is", report["missing_values_remaining"], "Column", "Values missing"),
        ("Columns renamed", report["columns_renamed"], "Standard name", "Original column"),
    ]
    left, right = st.columns(2)
    for index, (title, values, key_label, value_label) in enumerate(sections):
        with left if index % 2 == 0 else right:
            st.markdown(f"**{title}**")
            if values:
                st.dataframe(dict_to_frame(values, key_label, value_label), hide_index=True, use_container_width=True)
            else:
                st.caption("Nothing to report.")
    st.markdown("**Columns cleaned:** " + ", ".join(f"`{c}`" for c in report["columns_cleaned"]))
    st.markdown(f"**Release years repaired (wrong century):** {report['release_years_repaired']}")


def render_raw_vs_clean(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    """Show the raw and cleaned data side by side."""
    rows = st.slider("Rows to preview", 5, 50, 10, key="eda_preview_rows")
    left, right = st.columns(2)
    with left:
        st.subheader("Raw data")
        st.caption(f"{raw.shape[0]:,} rows × {raw.shape[1]} columns (original column names)")
        st.dataframe(raw.head(rows), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Cleaned data")
        st.caption(f"{clean.shape[0]:,} rows × {clean.shape[1]} columns (standardized)")
        st.dataframe(clean.head(rows), use_container_width=True, hide_index=True)


def render_figures(df: pd.DataFrame) -> None:
    """Show the Matplotlib figures from Phase 2 with download buttons."""
    names = list(MPL_BUILDERS)
    for start in range(0, len(names), 2):
        columns = st.columns(2)
        for column, name in zip(columns, names[start : start + 2]):
            with column:
                st.subheader(name)
                try:
                    png = render_mpl_png(name, df, dataframe_fingerprint(df))
                except eda.EDAError as error:
                    st.info(f"This figure can't be shown for the current data. {error}", icon="ℹ️")
                    continue
                except Exception as error:  # noqa: BLE001
                    st.warning(f"This figure could not be created ({type(error).__name__}).", icon="⚠️")
                    continue
                st.image(png, use_container_width=True)
                st.download_button(
                    "Download PNG",
                    png,
                    file_name=f"{name.lower().replace(' ', '_')}.png",
                    mime="image/png",
                    key=f"eda_png_{name}",
                )


def main() -> None:
    """Render the EDA report page."""
    data = get_app_data()
    page_header(
        "EDA Report",
        "How the data was cleaned and what it looks like, built from the Phase 2 analysis functions.",
        "🧪",
    )

    section = st.radio("Report section", SECTIONS, horizontal=True, key="eda_section", label_visibility="collapsed")
    full_scope = True
    if section in ("Overview", "Statistics", "Matplotlib Figures"):
        scope = st.radio(
            "Data scope",
            ["Full cleaned dataset", "Current sidebar selection"],
            horizontal=True,
            key="eda_scope",
            help="Choose whether the analysis covers every cleaned movie or only the filtered ones.",
        )
        full_scope = scope == "Full cleaned dataset"
    df = data.clean if full_scope else get_filtered_df(data.clean)
    require_data(df)

    with st.spinner(f"Preparing {section.lower()}..."):
        if section == "Overview":
            render_overview(df)
        elif section == "Statistics":
            render_statistics(df)
        elif section == "Cleaning Report":
            render_cleaning_report(data.report)
        elif section == "Raw vs Cleaned":
            render_raw_vs_clean(get_raw_data(), data.clean)
        else:
            render_figures(df)
    render_footer()


main()
