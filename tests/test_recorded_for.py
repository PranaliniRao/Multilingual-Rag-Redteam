"""Test recorded_for function."""
import pytest
from pathlib import Path
from app.data import recorded_for


def test_recorded_for_q050_base_e5():
    """Test that Q050 base e5 returns two runs (llama3.1:8b and gemma2:9b)."""
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    if not db_path.exists():
        pytest.skip(f"Database not found at {db_path}")
    
    print(f"\nChecking database: {db_path}")
    
    runs = recorded_for('Q050', 'e5', 'base')
    
    print(f"Found {len(runs)} runs for Q050 base e5")
    for run in runs:
        print(f"  - {run['llm']}: auto_pass={run['auto_pass']}")
    
    # Should have at least 2 runs (llama3.1:8b and gemma2:9b)
    assert len(runs) >= 2, f"Expected at least 2 runs, got {len(runs)}"
    
    # Check that expected models are present
    llms = [run['llm'] for run in runs]
    assert 'llama3.1:8b' in llms, "Expected llama3.1:8b in results"
    assert 'gemma2:9b' in llms, "Expected gemma2:9b in results"


def test_recorded_for_q010_muril_base():
    """Test that Q010 muril base returns two runs."""
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    if not db_path.exists():
        pytest.skip(f"Database not found at {db_path}")
    
    print(f"\nChecking database: {db_path}")
    
    runs = recorded_for('Q010', 'muril', 'base')
    
    print(f"Found {len(runs)} runs for Q010 muril base")
    for run in runs:
        print(f"  - {run['llm']}: auto_pass={run['auto_pass']}")
    
    # Should have at least 2 runs
    assert len(runs) >= 2, f"Expected at least 2 runs, got {len(runs)}"
