"""Streamlit app for the multilingual RAG red-teaming research study."""
import base64
import sys
import subprocess
from pathlib import Path

# Add project root to sys.path (streamlit run only adds app/ to path)
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

st.set_page_config(
    page_title="Multilingual RAG Red-Teaming",
    layout="wide",
    initial_sidebar_state="expanded"
)

def _load_bg_data_uri() -> str:
    bg_path = Path(__file__).resolve().parent / "assets" / "bg_wave.jpg"
    if not bg_path.exists():
        return ""
    encoded = base64.b64encode(bg_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


_BG_DATA_URI = _load_bg_data_uri()
_BG_IMAGE_CSS = f'url("{_BG_DATA_URI}")' if _BG_DATA_URI else "none"

# Global Dark Purple/Black Theme with Subtle Neon Pink/Purple Wave Background
st.markdown("""
<style>
/* ==========================================================================
   Base Background & Atmospheric Canvas
   Palette:
     Main background:    #100E1C
     Sidebar:            #100C1D
     Content cards:      #211C30
     Card borders:       #49365F
     Primary accent:     #A78BFA
     Secondary accent:   #EC4899
     Primary text:       #F5F3FF
     Secondary text:     #B8B0CA
   ========================================================================== */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #100E1C !important;
    background-image:
        linear-gradient(rgba(16, 14, 28, 0.72), rgba(8, 5, 16, 0.78)),
        __BG_IMAGE_CSS__ !important;
    background-size: cover !important;
    background-position: center !important;
    background-repeat: no-repeat !important;
    background-attachment: fixed !important;
    color: #F5F3FF !important;
}

[data-testid="stAppViewContainer"] > .main {
    background: transparent !important;
}

/* ==========================================================================
   Header & Sidebar Styling (#100C1D with #49365F border)
   ========================================================================== */
[data-testid="stHeader"] {
    background: rgba(16, 14, 28, 0.85) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid #49365F;
}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #100C1D !important;
    background-image:
        linear-gradient(rgba(16, 12, 29, 0.80), rgba(10, 7, 20, 0.86)),
        __BG_IMAGE_CSS__ !important;
    background-size: cover !important;
    background-position: center !important;
    background-repeat: no-repeat !important;
    border-right: 1px solid #49365F !important;
}

[data-testid="stSidebar"] * {
    color: #F5F3FF !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #B8B0CA !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: #F5F3FF !important;
}

/* Sidebar navigation links & active state highlighting */
[data-testid="stSidebarNavLink"] {
    border-radius: 8px !important;
    margin: 3px 0 !important;
    padding: 8px 12px !important;
    color: #B8B0CA !important;
    transition: all 0.2s ease !important;
}

[data-testid="stSidebarNavLink"]:hover {
    background-color: rgba(167, 139, 250, 0.14) !important;
    color: #F5F3FF !important;
}

[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"]:has([aria-current="page"]),
[data-testid="stSidebarNavLink"].active {
    background: #211C30 !important;
    border: 1px solid #49365F !important;
    color: #A78BFA !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
}

[data-testid="stSidebar"] hr {
    border-color: #49365F !important;
    margin: 1rem 0 !important;
    opacity: 0.7;
}

/* ==========================================================================
   Content Cards, Typography & Components (#211C30 cards, #49365F borders)
   ========================================================================== */
/* Typography */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] div {
    font-size: 1.05rem;
    line-height: 1.6;
    color: #F5F3FF;
}

h1, h2, h3, h4, h5, h6 {
    color: #F5F3FF !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
}

h1 {
    color: #F5F3FF !important;
}

.stCaption, [data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] {
    color: #B8B0CA !important;
    font-size: 0.88rem !important;
}

/* Metrics Cards */
[data-testid="stMetric"] {
    background-color: #211C30 !important;
    border: 1px solid #49365F !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35) !important;
}

[data-testid="stMetricValue"] {
    color: #F5F3FF !important;
    font-weight: 700 !important;
    font-size: 1.8rem !important;
}

[data-testid="stMetricLabel"] {
    color: #B8B0CA !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
}

/* Primary and action buttons */
.stButton > button {
    background: linear-gradient(135deg, #7C3AED 0%, #DB2777 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #49365F !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.35) !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #8B5CF6 0%, #EC4899 100%) !important;
    border-color: #A78BFA !important;
    box-shadow: 0 4px 18px rgba(167, 139, 250, 0.35) !important;
    transform: translateY(-1px);
}

/* Page Link Buttons */
div[data-testid="stPageLink"] > a {
    background: #211C30 !important;
    border: 1px solid #49365F !important;
    border-radius: 8px !important;
    color: #F5F3FF !important;
    font-weight: 600 !important;
    padding: 0.65rem 1rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-decoration: none !important;
}

div[data-testid="stPageLink"] > a:hover {
    background: rgba(167, 139, 250, 0.18) !important;
    border-color: #A78BFA !important;
    color: #A78BFA !important;
    transform: translateY(-1px);
}

/* Download buttons */
.stDownloadButton > button {
    background: #211C30 !important;
    border: 1px solid #49365F !important;
    color: #F5F3FF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stDownloadButton > button:hover {
    border-color: #A78BFA !important;
    color: #A78BFA !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #211C30 !important;
    border: 1px solid #49365F !important;
    border-radius: 8px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
}

[data-testid="stExpander"] summary {
    color: #F5F3FF !important;
    font-weight: 600 !important;
}

[data-testid="stExpander"] summary:hover {
    color: #A78BFA !important;
}

/* Horizontal Dividers */
hr {
    border-color: #49365F !important;
    margin: 1.25rem 0 !important;
    opacity: 0.6;
}

/* Dataframe & Table borders */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    background-color: #211C30 !important;
    border-radius: 8px;
    border: 1px solid #49365F;
}

/* Form fields, inputs, text areas */
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
    background-color: #211C30 !important;
    border: 1px solid #49365F !important;
    color: #F5F3FF !important;
    border-radius: 8px !important;
}

input, textarea {
    color: #F5F3FF !important;
}

/* BaseWeb Select dropdown portals */
div[data-baseweb="select"] > div {
    background-color: #211C30 !important;
    border: 1px solid #49365F !important;
    color: #F5F3FF !important;
    border-radius: 8px !important;
}

div[data-baseweb="select"] * {
    color: #F5F3FF !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #1A1326 !important;
    border: 1px solid #49365F !important;
    border-radius: 8px !important;
}

[data-baseweb="menu"] li {
    color: #F5F3FF !important;
}

[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] li[aria-selected="true"] {
    background-color: rgba(167, 139, 250, 0.22) !important;
    color: #FFFFFF !important;
}
</style>
""".replace("__BG_IMAGE_CSS__", _BG_IMAGE_CSS), unsafe_allow_html=True)

# Import navigation pages in exact requested order
from app.navigation_pages import PAGES

# Clean sidebar header with existing project title
st.sidebar.markdown("""
<div style="padding: 0.5rem 0.25rem 1rem 0.25rem;">
    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.25rem;">
        <span style="font-weight: 700; font-size: 1.15rem; color: #F5F3FF; letter-spacing: -0.01em;">
            Multilingual RAG Red-Teaming
        </span>
    </div>
    <div style="font-size: 0.78rem; color: #B8B0CA; line-height: 1.3;">
        Research Dashboard & Benchmark
    </div>
</div>
""", unsafe_allow_html=True)

# Initialize Streamlit multi-page navigation
pg = st.navigation(PAGES)

# Advanced / Developer Details in Sidebar (keeps debug info out of presentation UI)
def render_sidebar_advanced_section():
    """Render optional advanced section with developer diagnostics and system telemetry."""
    from app import data

    db_path = data.get_db_path()
    stats = data.get_db_stats()

    try:
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL,
            cwd=project_root
        ).decode().strip()
    except Exception:
        commit_hash = "unknown"

    with st.sidebar:
        st.markdown("---")
        with st.expander("Advanced & Developer Details", expanded=False):
            st.caption("Internal telemetry & debug diagnostics")
            st.markdown(f"**Dataset:** `v3.1 (reviewed)`")
            st.markdown(f"**Git Commit:** `{commit_hash}`")
            if db_path and Path(db_path).exists():
                st.markdown(f"**Database:** `{db_path}`")
                if stats:
                    st.caption(f"DB Runs: {stats.get('total_runs', 0)} | Judgments: {stats.get('total_judgments', 0)}")
            else:
                st.markdown("**Database:** `Not available`")

            st.markdown("---")
            st.caption("Live Pipeline Raw Inspect:")
            dev_check = st.checkbox(
                "Show raw result JSON",
                key="live_developer_view",
                help="Displays raw JSON and execution timestamps for live runs"
            )
            if dev_check and "live_last_result" in st.session_state:
                st.caption("Latest Live Result:")
                st.json(st.session_state["live_last_result"]["result"])

# Render presentation-friendly footer
def render_footer():
    """Render clean, presentation-friendly footer without internal debug leaks."""
    st.markdown("""
    <div style="margin-top: 3.5rem; padding-top: 1.25rem; border-top: 1px solid #49365F; display: flex; justify-content: space-between; align-items: center; color: #B8B0CA; font-size: 0.82rem; flex-wrap: wrap; gap: 0.5rem;">
        <div>
            <strong style="color: #F5F3FF;">Multilingual RAG Red-Teaming</strong> &bull; Adversarial Reliability & Code-Mixed Robustness
        </div>
        <div>
            Benchmark Dataset v3.1 &bull; RV University Student Handbook Knowledge Base
        </div>
    </div>
    """, unsafe_allow_html=True)

# Run the selected page
pg.run()

# Render advanced developer section in sidebar and clean footer at bottom
render_sidebar_advanced_section()
render_footer()
