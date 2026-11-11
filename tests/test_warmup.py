"""Tests for warmup functions in app/live_engine.py."""
import pytest
from unittest.mock import patch, MagicMock
from app import live_engine


def test_warmup_model_load_duration_conversion():
    """Test that warmup_model converts load_duration from nanoseconds to milliseconds."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "load_duration": 1234567890,  # nanoseconds
        "total_duration": 9876543210
    }
    fake_response.raise_for_status = MagicMock()
    
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.installed_models', return_value=['llama3.2:3b']), \
         patch('requests.post', return_value=fake_response):
        
        result = live_engine.warmup_model('llama3.2:3b')
        
        assert result["success"] is True
        assert result["load_duration_ms"] == pytest.approx(1234.56789)  # ns to ms
        assert result["total_duration_ms"] == pytest.approx(9876.54321)


def test_warmup_model_request_body_contains_keep_alive():
    """Test that warmup_model sends keep_alive in request body."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "load_duration": 1000000000,
        "total_duration": 2000000000
    }
    fake_response.raise_for_status = MagicMock()
    
    mock_post = MagicMock(return_value=fake_response)
    
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.installed_models', return_value=['llama3.2:3b']), \
         patch('requests.post', mock_post):
        
        live_engine.warmup_model('llama3.2:3b')
        
        # Check the request body
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['model'] == 'llama3.2:3b'
        assert payload['prompt'] == 'ok'
        assert payload['stream'] is False
        assert payload['options']['num_predict'] == 1
        assert payload['options']['keep_alive'] == '30m'


def test_warmup_model_ollama_down():
    """Test that warmup_model raises OllamaDown when Ollama is not running."""
    with patch('app.live_engine.ollama_status', return_value=False):
        with pytest.raises(live_engine.OllamaDown):
            live_engine.warmup_model('llama3.2:3b')


def test_warmup_model_missing():
    """Test that warmup_model raises ModelMissing when model is not installed."""
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.installed_models', return_value=['other:model']):
        with pytest.raises(live_engine.ModelMissing):
            live_engine.warmup_model('llama3.2:3b')


def test_model_resident_info_resident():
    """Test that model_resident_info returns resident info when model is resident."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "models": [
            {
                "name": "llama3.2:3b",
                "expires_at": "2026-11-12T10:00:00Z",
                "size": 4000000000,
                "vram": 3000000000
            }
        ]
    }
    fake_response.raise_for_status = MagicMock()
    
    with patch('requests.get', return_value=fake_response):
        result = live_engine.model_resident_info('llama3.2:3b')
        
        assert result is not None
        assert result["resident"] is True
        assert result["expiry"] == "2026-11-12T10:00:00Z"
        assert result["size"] == 4000000000
        assert result["vram"] == 3000000000


def test_model_resident_info_not_resident():
    """Test that model_resident_info returns resident=False when model is not resident."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "models": [
            {
                "name": "other:model",
                "expires_at": "2026-11-12T10:00:00Z"
            }
        ]
    }
    fake_response.raise_for_status = MagicMock()
    
    with patch('requests.get', return_value=fake_response):
        result = live_engine.model_resident_info('llama3.2:3b')
        
        assert result is not None
        assert result["resident"] is False
        assert result["expiry"] is None


def test_model_resident_info_error():
    """Test that model_resident_info returns None on error."""
    with patch('requests.get', side_effect=Exception("Network error")):
        result = live_engine.model_resident_info('llama3.2:3b')
        
        assert result is None
