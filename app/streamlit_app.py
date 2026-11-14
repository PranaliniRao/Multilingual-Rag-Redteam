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

/* Typography for questions and answers */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] div {
    font-family: "Noto Sans Kannada", "Nirmala UI", "Noto Sans Devanagari", sans-serif;
    font-size: 1.15em;
    line-height: 1.6;
}

/* Soft-bordered cards */
[data-testid="stBlock"] {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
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
    st.Page(interactive_rag_simulator.render, title="Replay (recorded study)", url_path="interactive-rag-simulator"),
    st.Page(live.render, title="Live demo (this laptop)", url_path="live"),
    st.Page(overview.render, title="Overview", url_path="overview"),
    st.Page(results.render, title="Results", url_path="results"),
    st.Page(question_explorer.render, title="Question Explorer", url_path="question-explorer"),
    st.Page(dataset.render, title="Dataset", url_path="dataset"),
]

pg = st.navigation(pages)

# Footer info
def render_footer():
    """Render footer with dataset version, commit hash, and DB stats."""
    from app import data
    import subprocess

    db_path = data.get_db_path()
    stats = data.get_db_stats()
    
    # Get commit hash
    try:
        commit_hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], 
                                            stderr=subprocess.DEVNULL, cwd=Path(__file__).parent.parent).decode().strip()
    except:
        commit_hash = "unknown"

    st.divider()
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.caption("Dataset: v3.1")

    with col2:
        st.caption(f"Commit: {commit_hash}")

    with col3:
        if db_path and Path(db_path).exists():
            st.caption(f"DB: {db_path}")
        else:
            st.caption("DB: Not available")

    with col4:
        st.caption("recorded results = study; live = this laptop")

# Run the selected page
pg.run()

# Render footer at the bottom
render_footer()
