import pytest
import streamlit.testing.v1 as stv
from pathlib import Path

ABS_WRAPPER = str(Path('tests/app_pages/simulator.py').absolute())

def test_sidebar_cascade_on_head():
    at = stv.AppTest.from_file(ABS_WRAPPER, default_timeout=30).run()

    # We can select Q004 if it's in the options, or just use whatever is selected by default.
    # By default, sim_question picks the first available. Let's inspect sim_question options.
    q_sb = at.sidebar.selectbox(key="sim_question")
    print("Available questions:", q_sb.options)

    # Let's select Q004 if available, or just use index 0
    # Let's test the embedding -> variant cascade:
    sb = lambda k: at.sidebar.selectbox(key=k)

    # Select e5 if available
    embeddings = sb("sim_embedding").options
    if "e5" in embeddings:
        sb("sim_embedding").select("e5").run()
        if "defense+normalize" in sb("sim_variant").options:
            sb("sim_variant").select("defense+normalize").run()

    # Switch to labse if available
    if "labse" in sb("sim_embedding").options:
        sb("sim_embedding").select("labse").run()
        assert sb("sim_variant").options == ["base"]
        assert sb("sim_variant").value == "base"
        assert not at.exception and not at.error and not at.warning

    # Switch to muril if available
    if "muril" in sb("sim_embedding").options:
        sb("sim_embedding").select("muril").run()
        assert sb("sim_variant").options == ["base"]
        assert sb("sim_variant").value == "base"
        assert not at.exception and not at.error and not at.warning

    # Back to e5
    if "e5" in sb("sim_embedding").options:
        sb("sim_embedding").select("e5").run()
        assert "base" in sb("sim_variant").options
        assert "defense" in sb("sim_variant").options
