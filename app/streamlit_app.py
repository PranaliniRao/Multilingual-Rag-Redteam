"""Streamlit app for the multilingual RAG red-teaming study."""
import sys
from pathlib import Path

# Add project root to sys.path (streamlit run only adds app/ to path)
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

# Sidebar theming: #F9EDF0 background, #261311 text
st.markdown("""
<style>
/* Sidebar background and text color */
[data-testid="stSidebar"] {
    background-color: #F9EDF0;
}
[data-testid="stSidebar"] * {
    color: #261311 !important;
}

/* Sidebar radio, selectbox, checkbox, slider text */
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stCheckbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stTextInput label,
[data-testid="stSidebar"] .stDateInput label {
    color: #261311 !important;
}

/* Sidebar selectbox options */
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #261311 !important;
}

/* Sidebar markdown and text */
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stText,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #261311 !important;
}

/* Sidebar expander */
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    color: #261311 !important;
}

/* Sidebar button text */
[data-testid="stSidebar"] button {
    color: #261311 !important;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="Multilingual RAG Red-Teaming",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import views
from app.views import interactive_rag_simulator, live, overview, results, question_explorer, dataset

# Define pages using st.Page with callable functions
# Interactive RAG Simulator is the DEFAULT (first) page
# Live demo is the SECOND page
pages = [
    st.Page(interactive_rag_simulator.render, title="Interactive RAG Simulator", url_path="interactive-rag-simulator"),
    st.Page(live.render, title="Live demo with small local models", url_path="live"),
    st.Page(overview.render, title="Overview", url_path="overview"),
    st.Page(results.render, title="Results", url_path="results"),
    st.Page(question_explorer.render, title="Question Explorer", url_path="question-explorer"),
    st.Page(dataset.render, title="Dataset", url_path="dataset"),
]

pg = st.navigation(pages)

# Footer info
def render_footer():
    """Render footer with dataset version, DB path, and row counts."""
    from app import data

    db_path = data.get_db_path()
    stats = data.get_db_stats()

    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.caption("Dataset: v3.1")

    with col2:
        if db_path and Path(db_path).exists():
            st.caption(f"DB: {db_path}")
        else:
            st.caption("DB: Not available")

    with col3:
        if stats:
            st.caption(f"Runs: {stats.get('total_runs', 0)} | Judgments: {stats.get('total_judgments', 0)}")
        else:
            st.caption("Runs: N/A | Judgments: N/A")

# Run the selected page
pg.run()

# Render footer at the bottom
render_footer()
