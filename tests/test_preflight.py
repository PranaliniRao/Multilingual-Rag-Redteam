"""Test preflight checks for Ollama models"""
import pytest
import requests
from unittest.mock import patch, MagicMock
from pipeline.preflight import check_model_installed, check_all_models_installed, preflight_experiment


def test_check_model_installed_success():
    """Test that check_model_installed returns True when model is installed"""
    with patch('pipeline.preflight.requests.get') as mock_get:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "models": [
                {"name": "llama3.2:1b"},
                {"name": "qwen2.5:3b"}
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response
        
        result = check_model_installed("llama3.2:1b")
        assert result is True


def test_check_model_installed_not_found():
    """Test that check_model_installed raises ValueError when model is not installed"""
    with patch('pipeline.preflight.requests.get') as mock_get:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "models": [
                {"name": "llama3.2:1b"},
                {"name": "qwen2.5:3b"}
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response
        
        with pytest.raises(ValueError) as exc_info:
            check_model_installed("qwen2.5:7b")
        
        assert "not installed" in str(exc_info.value)
        assert "qwen2.5:7b" in str(exc_info.value)
        assert "ollama pull qwen2.5:7b" in str(exc_info.value)


def test_check_model_installed_connection_error():
    """Test that check_model_installed raises ValueError on connection error"""
    with patch('pipeline.preflight.requests.get') as mock_get:
        mock_get.side_effect = requests.exceptions.ConnectionError("Connection refused")
        
        with pytest.raises(ValueError) as exc_info:
            check_model_installed("llama3.2:1b")
        
        assert "Cannot connect to Ollama" in str(exc_info.value)
        assert "ollama serve" in str(exc_info.value)


def test_check_all_models_installed():
    """Test that check_all_models_installed checks all models"""
    with patch('pipeline.preflight.check_model_installed') as mock_check:
        check_all_models_installed(["llama3.2:1b", "qwen2.5:3b"])
        
        assert mock_check.call_count == 2
        mock_check.assert_any_call("llama3.2:1b")
        mock_check.assert_any_call("qwen2.5:3b")


def test_preflight_experiment():
    """Test that preflight_experiment checks all required models"""
    with patch('pipeline.preflight.check_all_models_installed') as mock_check:
        preflight_experiment(
            llm_model="llama3.2:1b",
            judge_model="qwen2.5:3b",
            normalizer_model="llama3.2:1b"
        )
        
        # Should deduplicate: llama3.2:1b appears twice
        mock_check.assert_called_once_with(["llama3.2:1b", "qwen2.5:3b"])


def test_preflight_experiment_optional_judge():
    """Test that preflight_experiment works without judge model"""
    with patch('pipeline.preflight.check_all_models_installed') as mock_check:
        preflight_experiment(
            llm_model="llama3.2:1b",
            judge_model=None,
            normalizer_model=None
        )
        
        mock_check.assert_called_once_with(["llama3.2:1b"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
