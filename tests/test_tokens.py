"""Tests for token handling in streaming generation."""
import pytest
from unittest.mock import patch, MagicMock
from app import live_engine


def test_generate_streaming_non_streaming_token_counts():
    """Test that non-streaming mode returns prompt_eval_count and eval_count from Ollama."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "message": {
            "content": "Test answer"
        },
        "prompt_eval_count": 42,
        "eval_count": 17,
        "done_reason": "stop",
        "load_duration": 1000000000  # 1 second in nanoseconds
    }
    fake_response.raise_for_status = MagicMock()
    
    with patch('app.live_engine.check_model_installed'), \
         patch('requests.post', return_value=fake_response):
        
        result = live_engine.generate_streaming(
            [{"role": "user", "content": "Test"}],
            "llama3.2:3b",
            on_token=None
        )
        
        assert result["answer"] == "Test answer"
        assert result["prompt_eval_count"] == 42
        assert result["eval_count"] == 17
        assert result["load_time_ms"] == 1000  # ns to ms


def test_generate_streaming_with_fake_chunks():
    """Test streaming mode with fake chunks."""
    fake_response = MagicMock()
    
    # Simulate streaming response with load_duration in chunks
    chunks = [
        'data: {"message":{"content":"T"},"load_duration":500000000}\n',
        'data: {"message":{"content":"e"},"load_duration":600000000}\n',
        'data: {"message":{"content":"s"},"load_duration":700000000}\n',
        'data: [DONE]\n'
    ]
    
    def iter_lines():
        for chunk in chunks:
            yield chunk.encode('utf-8')
    
    fake_response.iter_lines = iter_lines
    fake_response.raise_for_status = MagicMock()
    
    token_callback = MagicMock()
    
    with patch('app.live_engine.check_model_installed'), \
         patch('requests.post', return_value=fake_response):
        
        result = live_engine.generate_streaming(
            [{"role": "user", "content": "Test"}],
            "llama3.2:3b",
            on_token=token_callback
        )
        
        assert result["answer"] == "Tes"
        # load_duration from last chunk (700ms)
        assert result["load_time_ms"] == 700
        # Check tokens were streamed
        assert token_callback.call_count == 3
        token_callback.assert_any_call("T")
        token_callback.assert_any_call("e")
        token_callback.assert_any_call("s")


def test_generate_streaming_load_duration_from_non_streaming():
    """Test that load_duration is extracted from non-streaming response."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "message": {
            "content": "Answer"
        },
        "prompt_eval_count": 10,
        "eval_count": 5,
        "done_reason": "stop",
        "load_duration": 2500000000  # 2.5 seconds in nanoseconds
    }
    fake_response.raise_for_status = MagicMock()
    
    with patch('app.live_engine.check_model_installed'), \
         patch('requests.post', return_value=fake_response):
        
        result = live_engine.generate_streaming(
            [{"role": "user", "content": "Test"}],
            "llama3.2:3b",
            on_token=None
        )
        
        assert result["load_time_ms"] == 2500  # ns to ms
