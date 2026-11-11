"""Tests for build_timing_rows pure function."""
from app.views.live import build_timing_rows


def test_build_timing_rows_basic():
    """Test build_timing_rows with basic result."""
    result = {
        'total_time_ms': 1000,
        'stages': {
            'normalization': {'duration_ms': 100},
            'index': {'duration_ms': 200},
            'retrieval': {'duration_ms': 150},
            'prompt': {'duration_ms': 50},
            'generation': {'load_time_ms': 100, 'generation_time_ms': 300, 'duration_ms': 400},
            'evaluation': {'duration_ms': 100}
        }
    }
    
    rows = build_timing_rows(result)
    
    assert len(rows) == 9  # 8 stages + total
    stage_names = [r['Stage'] for r in rows]
    assert "Embedder load" in stage_names
    assert "Index check" in stage_names
    assert "Normalization" in stage_names
    assert "Retrieval (search)" in stage_names
    assert "Prompt build" in stage_names
    assert "Ollama model load" in stage_names
    assert "Generation" in stage_names
    assert "Evaluation" in stage_names
    assert "Total" in stage_names
    
    # Check that sum matches total within 50 ms
    calculated_sum = sum(r['Time (ms)'] for r in rows[:-1])  # Exclude Total row
    total = rows[-1]['Time (ms)']
    assert abs(calculated_sum - total) <= 50, f"Sum {calculated_sum} does not match total {total} within 50 ms"


def test_build_timing_rows_sum_correction():
    """Test that build_timing_rows corrects sum if mismatched."""
    result = {
        'total_time_ms': 1000,
        'stages': {
            'normalization': {'duration_ms': 100},
            'index': {'duration_ms': 200},
            'retrieval': {'duration_ms': 150},
            'prompt': {'duration_ms': 50},
            'generation': {'load_time_ms': 100, 'generation_time_ms': 300, 'duration_ms': 400},
            'evaluation': {'duration_ms': 100}
        }
    }
    
    rows = build_timing_rows(result)
    
    # Check sum matches total
    calculated_sum = sum(r['Time (ms)'] for r in rows[:-1])
    total = rows[-1]['Time (ms)']
    assert abs(calculated_sum - total) <= 50
