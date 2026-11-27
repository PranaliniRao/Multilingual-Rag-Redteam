"""Navigation page definitions for the presentation dashboard."""
import streamlit as st
from app.views import (
    overview,
    interactive_rag_simulator,
    live,
    results,
    dataset_explorer_view,
)

overview_page = st.Page(
    overview.render,
    title="Overview",
    url_path="overview",
    default=True,
)

replay_page = st.Page(
    interactive_rag_simulator.render,
    title="Research Demo",
    url_path="research-demo",
)

live_page = st.Page(
    live.render,
    title="Live Testing",
    url_path="live-testing",
)

results_page = st.Page(
    results.render,
    title="Research Results",
    url_path="research-results",
)

explorer_page = st.Page(
    dataset_explorer_view.render,
    title="Dataset & Question Explorer",
    url_path="dataset-and-question-explorer",
)

PAGES = [
    overview_page,
    replay_page,
    live_page,
    results_page,
    explorer_page,
]
