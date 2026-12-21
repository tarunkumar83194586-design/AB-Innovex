"""Smoke tests that run every Streamlit page (with the sidebar) end to end."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from utils import data_service
from utils import filters as F

HARNESS = """
import streamlit as st
from utils.data_service import get_app_data
from utils.filters import render_sidebar
render_sidebar(get_app_data().clean)
exec(compile(open("pages/{page}.py").read(), "pages/{page}.py", "exec"))
"""

PAGES = ["about", "insights_page", "movie_explorer"]
DASHBOARD_SECTIONS = ["Ratings & Votes", "Genres", "Time & Runtime", "People & Relationships", "Data Table"]
EDA_SECTIONS = ["Overview", "Statistics", "Cleaning Report", "Raw vs Cleaned", "Matplotlib Figures"]


def run_page(page: str, **state: object) -> AppTest:
    app = AppTest.from_string(HARNESS.format(page=page), default_timeout=120)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def assert_healthy(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


@pytest.mark.parametrize("page", PAGES)
def test_simple_pages_render(page: str) -> None:
    assert_healthy(run_page(page))


def test_home_page_renders() -> None:
    # st.page_link only works inside the real router, so it is stubbed here.
    harness = "import streamlit as st\nst.page_link = lambda *args, **kwargs: None\n" + HARNESS.format(page="home")
    assert_healthy(AppTest.from_string(harness, default_timeout=120).run())


def test_navigation_registers_every_page_file() -> None:
    from app import build_pages

    pages = build_pages()  # st.Page raises if a page file is missing
    assert len(pages) == 6


@pytest.mark.parametrize("section", DASHBOARD_SECTIONS)
def test_dashboard_sections(section: str) -> None:
    app = run_page("dashboard", dash_section=section)
    assert_healthy(app)
    assert len(app.metric) >= 8  # 7 KPI cards + sidebar match count


@pytest.mark.parametrize("section", EDA_SECTIONS)
def test_eda_sections(section: str) -> None:
    assert_healthy(run_page("eda_report", eda_section=section))


def test_filters_change_the_results() -> None:
    everything = run_page("dashboard")
    filtered = run_page("dashboard", **{F.KEY_GENRE: ["Documentary"]})
    assert_healthy(filtered)
    assert filtered.sidebar.metric[0].value != everything.sidebar.metric[0].value


@pytest.mark.parametrize("page", ["dashboard", "insights_page", "movie_explorer", "eda_report"])
def test_zero_results_show_a_friendly_empty_state(page: str) -> None:
    app = run_page(page, **{F.KEY_SEARCH: "zzzzqqqq"})
    assert not app.exception
    assert any("No movies match" in w.value for w in app.warning)


def test_tiny_selection_does_not_crash_any_dashboard_section() -> None:
    for section in DASHBOARD_SECTIONS:
        assert not run_page("dashboard", **{F.KEY_SEARCH: "godfather"}, dash_section=section).exception


def test_missing_dataset_shows_error_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing():
        raise data_service.DataLoadError("Dataset not found at 'data/movies.csv'.")

    monkeypatch.setattr(data_service, "get_dataframe", missing)
    data_service.load_clean_data.clear()
    app = run_page("about")
    assert not app.exception
    assert any("could not be loaded" in e.value for e in app.error)
    data_service.load_clean_data.clear()
