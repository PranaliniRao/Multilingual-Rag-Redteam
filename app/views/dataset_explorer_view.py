"""Combined Dataset & Question Explorer page for presentation dashboard."""
import streamlit as st
from app.views import question_explorer, dataset


def render():
    """Render combined Dataset & Question Explorer view using sub-navigation."""
    subnav = st.radio(
        "Explorer Section",
        ["Question Explorer", "Benchmark Dataset Table"],
        horizontal=True,
        label_visibility="collapsed",
        key="dataset_question_subnav"
    )

    if subnav == "Question Explorer":
        question_explorer.render()
    else:
        dataset.render()


if __name__ == "__main__":
    render()
