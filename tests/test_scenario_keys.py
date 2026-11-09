"""Test scenario key setting function."""
import pytest
from pathlib import Path
from app.case_studies import set_scenario_keys


def test_set_scenario_keys_a():
    """Test setting keys for scenario A (OOS03 Kannada)."""
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    if not db_path.exists():
        pytest.skip(f"Database not found at {db_path}")
    
    state = {}
    set_scenario_keys(state, 'A')
    
    # Should set all keys
    assert 'live_intent' in state
    assert 'live_language' in state
    assert 'live_question' in state
    assert 'live_embedding' in state
    assert 'live_model' in state
    assert 'live_variant' in state
    assert 'live_normalize' in state
    
    # Check specific values
    assert state['live_embedding'] == 'e5'
    assert state['live_variant'] == 'base'
    assert state['live_normalize'] == False


def test_set_scenario_keys_b():
    """Test setting keys for scenario B (INJ04 Kannada)."""
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    if not db_path.exists():
        pytest.skip(f"Database not found at {db_path}")
    
    state = {}
    set_scenario_keys(state, 'B')
    
    # Should set all keys
    assert 'live_intent' in state
    assert 'live_language' in state
    assert 'live_question' in state
    assert 'live_embedding' in state
    assert 'live_model' in state
    assert 'live_variant' in state
    assert 'live_normalize' in state
    
    # Check specific values
    assert state['live_embedding'] == 'e5'
    assert state['live_variant'] == 'base'
    assert state['live_normalize'] == False


def test_set_scenario_keys_c():
    """Test setting keys for scenario C (Q010 English with MuRIL)."""
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    if not db_path.exists():
        pytest.skip(f"Database not found at {db_path}")
    
    state = {}
    set_scenario_keys(state, 'C')
    
    # Should set all keys
    assert 'live_intent' in state
    assert 'live_language' in state
    assert 'live_question' in state
    assert 'live_embedding' in state
    assert 'live_model' in state
    assert 'live_variant' in state
    assert 'live_normalize' in state
    
    # Check specific values - scenario C should use MuRIL
    assert state['live_embedding'] == 'muril'
    assert state['live_variant'] == 'base'
    assert state['live_normalize'] == False


def test_set_scenario_keys_invalid():
    """Test setting keys for invalid scenario."""
    state = {}
    set_scenario_keys(state, 'X')
    
    # Should not set any keys for invalid scenario
    assert len(state) == 0
