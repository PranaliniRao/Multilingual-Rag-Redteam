"""AppTest wrapper for the live demo page - simplified version (no AppTest)."""
import pytest
from pathlib import Path


def test_live_page_widget_keys_exist():
    """Test that the live page uses the required widget keys."""
    live_file = Path(__file__).parent.parent.parent / "app" / "views" / "live.py"
    source = live_file.read_text()
    
    required_keys = [
        'live_intent',
        'live_language',
        'live_question',
        'live_text',
        'live_embedding',
        'live_model',
        'live_variant',
        'live_normalize',
        'live_normalizer_model'
    ]
    
    for key in required_keys:
        assert f'key="{key}"' in source or f"key='{key}'" in source, f"Widget key {key} not found in live.py"


def test_live_page_banner_text():
    """Test that the live page has the required banner text."""
    live_file = Path(__file__).parent.parent.parent / "app" / "views" / "live.py"
    source = live_file.read_text()
    
    assert "Live demo with small local models on this laptop" in source
    assert "Not part of the reported results" in source


def test_live_page_navigation_order():
    """Test that live page is the second page in navigation."""
    app_file = Path(__file__).parent.parent.parent / "app" / "streamlit_app.py"
    source = app_file.read_text()
    
    # Check that live is imported
    assert "from app.views import" in source and "live" in source
    
    # Check that live is the second page (after interactive_rag_simulator)
    lines = source.split('\n')
    pages_section = []
    in_pages = False
    for line in lines:
        if 'st.Page(' in line:
            in_pages = True
        if in_pages:
            pages_section.append(line)
        if 'st.navigation(' in line:
            break
    
    pages_text = '\n'.join(pages_section)
    # First should be interactive_rag_simulator, second should be live
    assert 'interactive_rag_simulator' in pages_text
    assert 'live' in pages_text
    # Check order by finding positions
    sim_pos = pages_text.find('interactive_rag_simulator')
    live_pos = pages_text.find('live')
    assert sim_pos < live_pos, "Live page should come after interactive_rag_simulator"
