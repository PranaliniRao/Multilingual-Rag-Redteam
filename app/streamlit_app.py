"""Streamlit app for the multilingual RAG red-teaming study."""
import sys
from pathlib import Path

# Add project root to sys.path (streamlit run only adds app/ to path)
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

st.set_page_config(
    page_title="Multilingual RAG Red-Teaming",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import views
from app.views import overview, results, question_explorer, dataset, methods, try_question, guided_tour

# Define pages using st.Page with callable functions
pages = [
    st.Page(guided_tour.render, title="Guided Tour", icon="🎯", url_path="guided-tour"),
    st.Page(overview.render, title="Overview", icon="📊", url_path="overview"),
    st.Page(results.render, title="Results", icon="📈", url_path="results"),
    st.Page(question_explorer.render, title="Question Explorer", icon="🔍", url_path="question-explorer"),
    st.Page(try_question.render, title="Try a Question", icon="⚡", url_path="try-question"),
    st.Page(dataset.render, title="Dataset", icon="📚", url_path="dataset"),
    st.Page(methods.render, title="Methods and Limits", icon="⚙️", url_path="methods"),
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
        st.caption(f"Dataset: v3.1")
    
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
