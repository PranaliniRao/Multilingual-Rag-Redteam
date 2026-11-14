"""Tests for timing measurement with fake clock."""
import pytest
from unittest.mock import patch, MagicMock
from app import live_engine
import time


def test_timing_with_fake_clock_no_negative():
    """Test that timing measurements are non-negative with fake clock."""
    time_counter = [0.0]
    
    def fake_perf_counter():
        time_counter[0] += 0.1
        return time_counter[0]
    
    with patch('app.live_engine.time.perf_counter', side_effect=fake_perf_counter), \
         patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.get_embedder', return_value=MagicMock()), \
         patch('app.live_engine.ensure_index', return_value=MagicMock()), \
         patch('app.live_engine.retrieve_passages', return_value=[]), \
         patch('app.live_engine.build_messages', return_value=[]), \
         patch('app.live_engine.generate_streaming', return_value={"answer": "test", "prompt_eval_count": 10, "eval_count": 5, "load_time_ms": 100, "generation_time_ms": 200}):
        
        result = live_engine.run_pipeline(
            "test question",
            "e5",
            "llama3.2:3b",
            variant="base",
            normalize=False
        )
        
        # All durations must be >= 0
        assert result["normalization"]["duration_ms"] >= 0
        assert result["embedder"]["duration_ms"] >= 0
        assert result["index"]["duration_ms"] >= 0
        assert result["retrieval"]["duration_ms"] >= 0
        assert result["messages"]["duration_ms"] >= 0
        assert result["generation"]["duration_ms"] >= 0
        assert result["total_time_ms"] >= 0


def test_timing_rows_sum_to_total():
    """Test that timing rows sum to total within 50 ms."""
    time_counter = [0.0]
    
    def fake_perf_counter():
        time_counter[0] += 0.1
        return time_counter[0]
    
    with patch('app.live_engine.time.perf_counter', side_effect=fake_perf_counter), \
         patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.get_embedder', return_value=MagicMock()), \
         patch('app.live_engine.ensure_index', return_value=MagicMock()), \
         patch('app.live_engine.retrieve_passages', return_value=[]), \
         patch('app.live_engine.build_messages', return_value=[]), \
         patch('app.live_engine.generate_streaming', return_value={"answer": "test", "prompt_eval_count": 10, "eval_count": 5, "load_time_ms": 100, "generation_time_ms": 200}):
        
        result = live_engine.run_pipeline(
            "test question",
            "e5",
            "llama3.2:3b",
            variant="base",
            normalize=False
        )
        
        # Build timing rows
        from app.views.live import build_timing_rows
        rows = build_timing_rows(result)
        
        # Sum of individual stage times
        stage_sum = sum(r["Time (ms)"] for r in rows if r["Stage"] != "Total")
        total_ms = result["total_time_ms"]
        
        # Should be within 50 ms
        assert abs(stage_sum - total_ms) <= 50, f"Stage sum {stage_sum} vs total {total_ms}"


def test_format_token_count():
    """Test format_token_count function."""
    assert live_engine.format_token_count(42) == "42"
    assert live_engine.format_token_count(0) == "n/a (prompt cached by Ollama)"
    assert live_engine.format_token_count(None) == "n/a (prompt cached by Ollama)"


def test_prompt_segments_base():
    """Test prompt_segments for base variant."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Question: test"}
    ]
    segments = live_engine.prompt_segments("base", messages)
    
    assert len(segments) == 2
    assert segments[0]["text"] == "You are a helpful assistant."
    assert segments[0]["is_added"] is False
    assert segments[0]["role"] == "system"
    assert segments[1]["text"] == "Question: test"
    assert segments[1]["is_added"] is False


def test_prompt_segments_defense():
    """Test prompt_segments for defense variant."""
    from pipeline.generate import BASE, DEFENSE
    messages = [
        {"role": "system", "content": BASE + DEFENSE},
        {"role": "user", "content": "Question: test"}
    ]
    segments = live_engine.prompt_segments("defense", messages)
    
    # Should be 3 segments: BASE (not added), DEFENSE (added), user message (not added)
    assert len(segments) == 3
    assert segments[0]["text"] == BASE
    assert segments[0]["is_added"] is False
    assert segments[0]["role"] == "system"
    assert segments[1]["text"] == DEFENSE
    assert segments[1]["is_added"] is True
    assert segments[1]["role"] == "system"
    assert segments[2]["text"] == "Question: test"
    assert segments[2]["is_added"] is False


def test_prompt_segments_no_context():
    """Test prompt_segments for no_context variant."""
    from pipeline.generate import NO_CONTEXT_SYSTEM
    messages = [
        {"role": "system", "content": NO_CONTEXT_SYSTEM},
        {"role": "user", "content": "Question: test"}
    ]
    segments = live_engine.prompt_segments("no_context", messages)
    
    assert len(segments) == 2
    assert segments[0]["text"] == NO_CONTEXT_SYSTEM
    assert segments[0]["is_added"] is False
    assert segments[0]["role"] == "system"
