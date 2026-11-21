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
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ambient Animated Futuristic Dark Background & Theme
st.markdown("""
<div class="cyber-ambient-bg" aria-hidden="true">
    <div class="bg-glow-mesh"></div>
    <div class="bg-ribbon bg-ribbon-1"></div>
    <div class="bg-ribbon bg-ribbon-2"></div>
    <div class="bg-ribbon bg-ribbon-3"></div>
    <div class="bg-ribbon bg-ribbon-4"></div>
    <div class="bg-grain"></div>
</div>

<style>
/* ==========================================================================
   Base Background & Atmospheric Canvas
   ========================================================================== */
.stApp {
    background-color: #080B18 !important;
    color: #E6E9F2;
}

[data-testid="stAppViewContainer"] {
    background: transparent !important;
    position: relative;
    z-index: 1;
}

/* Zero-height host container for the fixed ambient background */
[data-testid="stElementContainer"]:has(.cyber-ambient-bg) {
    position: absolute;
    height: 0;
    min-height: 0;
    margin: 0;
    padding: 0;
    overflow: hidden;
}

.cyber-ambient-bg {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    overflow: hidden;
    pointer-events: none !important;
    user-select: none;
    z-index: 0;
    background-color: #080B18;
    background-image: 
        radial-gradient(ellipse 90% 60% at 50% -15%, rgba(59, 40, 116, 0.45) 0%, transparent 70%),
        radial-gradient(circle 700px at 85% 25%, rgba(155, 92, 255, 0.16) 0%, transparent 60%),
        radial-gradient(circle 600px at 15% 75%, rgba(240, 91, 190, 0.13) 0%, transparent 55%),
        linear-gradient(180deg, #0a0d20 0%, #080B18 55%, #05060e 100%);
}

/* ==========================================================================
   Abstract Flowing Light Ribbons & Ambient Glow
   ========================================================================== */
.bg-glow-mesh {
    position: absolute;
    inset: -20%;
    width: 140%;
    height: 140%;
    pointer-events: none;
    background: 
        radial-gradient(ellipse 45% 35% at 20% 30%, rgba(155, 92, 255, 0.18) 0%, transparent 70%),
        radial-gradient(ellipse 40% 40% at 75% 65%, rgba(240, 91, 190, 0.15) 0%, transparent 65%),
        radial-gradient(ellipse 35% 30% at 65% 20%, rgba(79, 70, 229, 0.18) 0%, transparent 60%),
        radial-gradient(ellipse 30% 35% at 40% 85%, rgba(155, 92, 255, 0.12) 0%, transparent 60%);
    filter: blur(55px);
    animation: meshPulse 22s ease-in-out infinite alternate;
    will-change: transform, opacity;
}

/* Ribbon 1: Primary Grand Arch (Sweeping luminous curve inspired by reference) */
.bg-ribbon-1 {
    position: absolute;
    width: 700px;
    height: 1250px;
    right: 22%;
    bottom: -320px;
    pointer-events: none;
    border-radius: 50% 50% 40% 40% / 65% 65% 35% 35%;
    border-top: 3.5px solid #F05BBE;
    border-left: 2.5px solid #9B5CFF;
    border-right: 1.5px solid rgba(240, 91, 190, 0.35);
    border-bottom: transparent;
    filter: 
        drop-shadow(0 0 12px #F05BBE)
        drop-shadow(0 0 35px #9B5CFF)
        drop-shadow(0 0 80px rgba(155, 92, 255, 0.45))
        blur(1.5px);
    opacity: 0.85;
    transform: rotate(8deg);
    animation: flowArch1 22s ease-in-out infinite alternate;
    will-change: transform;
}

/* Ribbon 2: Inner Arch (Nested luminous arch with radiant core) */
.bg-ribbon-2 {
    position: absolute;
    width: 440px;
    height: 880px;
    right: 29%;
    bottom: -340px;
    pointer-events: none;
    border-radius: 50% 50% 35% 35% / 70% 70% 30% 30%;
    border-top: 3.5px solid #FFA6E8;
    border-left: 2px solid #F05BBE;
    border-right: 2px solid #9B5CFF;
    border-bottom: transparent;
    filter: 
        drop-shadow(0 0 10px #FFA6E8)
        drop-shadow(0 0 25px #F05BBE)
        drop-shadow(0 0 60px #9B5CFF)
        blur(1px);
    opacity: 0.82;
    transform: rotate(5deg);
    animation: flowArch2 18s ease-in-out infinite alternate;
    will-change: transform;
}

/* Ribbon 3: Left Sweeping Aurora Wave */
.bg-ribbon-3 {
    position: absolute;
    width: 950px;
    height: 1100px;
    left: -220px;
    top: -160px;
    pointer-events: none;
    border-radius: 40% 60% 70% 30% / 40% 50% 60% 50%;
    border-right: 3.5px solid #9B5CFF;
    border-bottom: 2.5px solid #F05BBE;
    border-top: transparent;
    border-left: transparent;
    filter: 
        drop-shadow(0 0 16px #9B5CFF)
        drop-shadow(0 0 45px #F05BBE)
        drop-shadow(0 0 95px rgba(79, 70, 229, 0.4))
        blur(2.5px);
    opacity: 0.72;
    transform: rotate(-14deg);
    animation: flowWaveLeft 25s ease-in-out infinite alternate;
    will-change: transform;
}

/* Ribbon 4: Right Peripheral Vertical Light Trail */
.bg-ribbon-4 {
    position: absolute;
    width: 580px;
    height: 1050px;
    right: -130px;
    top: -60px;
    pointer-events: none;
    border-radius: 50% 40% 60% 50% / 60% 35% 65% 40%;
    border-left: 3px solid #F05BBE;
    border-top: 2px solid #9B5CFF;
    border-right: transparent;
    border-bottom: transparent;
    filter: 
        drop-shadow(0 0 15px #F05BBE)
        drop-shadow(0 0 40px #9B5CFF)
        drop-shadow(0 0 85px rgba(155, 92, 255, 0.35))
        blur(2px);
    opacity: 0.65;
    transform: rotate(14deg);
    animation: flowTrailRight 20s ease-in-out infinite alternate;
    will-change: transform;
}

/* ==========================================================================
   Subtle Analog Film Grain
   ========================================================================== */
.bg-grain {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: 0.035;
    pointer-events: none;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)'/%3E%3C/svg%3E");
    background-repeat: repeat;
    background-size: 150px 150px;
}

/* ==========================================================================
   Smooth Ambient Keyframe Animations (18-25s slow ambient cycles)
   ========================================================================== */
@keyframes flowArch1 {
    0% {
        transform: translate3d(0, 0, 0) rotate(8deg) scale(1);
    }
    50% {
        transform: translate3d(-28px, -40px, 0) rotate(11deg) scale(1.02);
    }
    100% {
        transform: translate3d(18px, -65px, 0) rotate(6deg) scale(0.98);
    }
}

@keyframes flowArch2 {
    0% {
        transform: translate3d(0, 0, 0) rotate(5deg) scale(1);
    }
    50% {
        transform: translate3d(24px, -32px, 0) rotate(2deg) scale(1.04);
    }
    100% {
        transform: translate3d(-18px, -55px, 0) rotate(8deg) scale(0.97);
    }
}

@keyframes flowWaveLeft {
    0% {
        transform: translate3d(0, 0, 0) rotate(-14deg) scale(1);
    }
    50% {
        transform: translate3d(32px, 22px, 0) rotate(-10deg) scale(1.04);
    }
    100% {
        transform: translate3d(-22px, 42px, 0) rotate(-16deg) scale(1.01);
    }
}

@keyframes flowTrailRight {
    0% {
        transform: translate3d(0, 0, 0) rotate(14deg) scale(1);
    }
    50% {
        transform: translate3d(-20px, 28px, 0) rotate(17deg) scale(1.03);
    }
    100% {
        transform: translate3d(16px, -24px, 0) rotate(12deg) scale(0.98);
    }
}

@keyframes meshPulse {
    0% {
        transform: scale(1) translate3d(0, 0, 0);
        opacity: 0.85;
    }
    50% {
        transform: scale(1.05) translate3d(-15px, 12px, 0);
        opacity: 1;
    }
    100% {
        transform: scale(0.97) translate3d(12px, -10px, 0);
        opacity: 0.9;
    }
}

/* Respect Reduced Motion */
@media (prefers-reduced-motion: reduce) {
    .bg-ribbon-1,
    .bg-ribbon-2,
    .bg-ribbon-3,
    .bg-ribbon-4,
    .bg-glow-mesh {
        animation: none !important;
    }
}

/* Mobile & Tablet Responsiveness */
@media (max-width: 768px) {
    .bg-ribbon-1 {
        width: 400px;
        height: 750px;
        right: 5%;
        bottom: -220px;
    }
    .bg-ribbon-2 {
        width: 270px;
        height: 540px;
        right: 12%;
        bottom: -240px;
    }
    .bg-ribbon-3 {
        width: 520px;
        height: 680px;
        left: -140px;
        top: -90px;
    }
    .bg-ribbon-4 {
        width: 320px;
        height: 620px;
        right: -90px;
    }
}

/* ==========================================================================
   Header & Sidebar Styling (Dark Frosted Glass)
   ========================================================================== */
[data-testid="stHeader"] {
    background: rgba(8, 11, 24, 0.75) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(155, 92, 255, 0.15);
}

[data-testid="stSidebar"] {
    background-color: rgba(12, 14, 30, 0.88) !important;
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(155, 92, 255, 0.18) !important;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stCheckbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stTextInput label,
[data-testid="stSidebar"] .stDateInput label {
    color: #F1F3F9 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #F1F3F9 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: rgba(22, 25, 52, 0.8) !important;
    border-color: rgba(155, 92, 255, 0.3) !important;
}

[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stText,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    color: #F1F3F9 !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(155, 92, 255, 0.2) !important;
}

/* ==========================================================================
   Content Cards, Typography & Components
   ========================================================================== */
/* Typography for questions and answers */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] div {
    font-family: "Noto Sans Kannada", "Nirmala UI", "Noto Sans Devanagari", sans-serif;
    font-size: 1.12em;
    line-height: 1.6;
    color: #E6E9F2;
}

h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
    font-weight: 600;
}

h1 {
    background: linear-gradient(135deg, #FFFFFF 65%, #FFA6E8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Dark glass cards */
[data-testid="stBlock"] {
    background: rgba(16, 17, 38, 0.65);
    border: 1px solid rgba(155, 92, 255, 0.2);
    border-radius: 10px;
    padding: 16px;
    margin: 8px 0;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
}

[data-testid="stBlock"]:hover {
    border-color: rgba(240, 91, 190, 0.35);
    box-shadow: 0 4px 24px rgba(155, 92, 255, 0.15);
}

/* Metrics */
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

/* Primary and secondary buttons */
.stButton > button {
    background: linear-gradient(135deg, rgba(155, 92, 255, 0.85), rgba(240, 91, 190, 0.85)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.25s ease;
    box-shadow: 0 2px 12px rgba(155, 92, 255, 0.25);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #9B5CFF, #F05BBE) !important;
    box-shadow: 0 4px 20px rgba(240, 91, 190, 0.45) !important;
    transform: translateY(-1px);
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(16, 17, 38, 0.55);
    border: 1px solid rgba(155, 92, 255, 0.2) !important;
    border-radius: 8px;
}

[data-testid="stExpander"] summary {
    color: #E2E8F0 !important;
}

/* Horizontal Dividers */
hr {
    border-color: rgba(155, 92, 255, 0.2) !important;
}

/* Dataframe & Table borders */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 8px;
    border: 1px solid rgba(155, 92, 255, 0.2);
}

/* BaseWeb Select dropdown portals */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #101228 !important;
    border: 1px solid rgba(155, 92, 255, 0.3) !important;
    color: #E6E9F2 !important;
}

[data-baseweb="menu"] li:hover {
    background-color: rgba(155, 92, 255, 0.22) !important;
}

/* Captions */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #8E99A8 !important;
}
</style>
""", unsafe_allow_html=True)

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
