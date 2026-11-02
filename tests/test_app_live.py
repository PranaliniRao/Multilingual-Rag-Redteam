"""Unit tests for app/live.py."""
import pytest
from unittest.mock import Mock, patch
from app import live


def test_get_installed_models_success():
    """Test getting installed models on success."""
    with patch('app.live.requests.get') as mock_get:
        mock_response = Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3.2:1b"}, {"name": "gemma2:9b"}]}
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        models = live.get_installed_models()
        assert models == ["llama3.2:1b", "gemma2:9b"]


def test_get_installed_models_failure():
    """Test getting installed models on failure."""
    with patch('app.live.requests.get') as mock_get:
        mock_get.side_effect = Exception("Connection error")
        
        with pytest.raises(ValueError, match="Cannot connect to Ollama"):
            live.get_installed_models()


def test_load_embedding_model():
    """Test loading embedding model."""
    # Mock the EMBEDDERS
    with patch('app.live.EMBEDDERS', {'e5': Mock}):
        emb = live.load_embedding_model('e5')
        assert emb is not None
        # Second call should return cached instance
        emb2 = live.load_embedding_model('e5')
        assert emb is emb2


def test_free_embedding_model():
    """Test freeing embedding model."""
    with patch('app.live.EMBEDDERS', {'e5': Mock}):
        live.load_embedding_model('e5')
        live.free_embedding_model('e5')
        assert 'e5' not in live._embedding_cache


def test_live_normalize_not_needed():
    """Test normalization for languages that don't need it."""
    result = live.live_normalize("Hello", "en", "llama3.2:1b")
    assert result['status'] == "not_needed"
    assert result['normalized'] == "Hello"


def test_live_normalize_success():
    """Test successful normalization."""
    with patch('app.live.normalize_query') as mock_normalize:
        mock_normalize.return_value = "Hello world"
        with patch('app.live.check_model_installed'):
            result = live.live_normalize("ನಮಸ್ಟ್", "kn", "llama3.2:1b")
            assert result['status'] == "success"
            assert result['normalized'] == "Hello world"


def test_live_normalize_error():
    """Test normalization error."""
    with patch('app.live.normalize_query') as mock_normalize:
        mock_normalize.return_value = "ERROR: API error"
        with patch('app.live.check_model_installed'):
            result = live.live_normalize("ನಮಸ್ಟ್", "kn", "llama3.2:1b")
            assert result['status'] == "error"
            assert "API error" in result['error']


def test_live_retrieve():
    """Test retrieval."""
    with patch('app.live.retrieve') as mock_retrieve:
        mock_retrieve.return_value = [
            {"id": "KB01", "text": "80% attendance", "score": 0.95},
            {"id": "KB02", "text": "CIE weightage", "score": 0.80}
        ]
        results = live.live_retrieve("What is attendance?", "e5")
        assert len(results) == 2
        assert results[0]['id'] == "KB01"


def test_live_generate():
    """Test generation."""
    with patch('app.live.generate') as mock_generate:
        mock_generate.return_value = {
            "content": "80% attendance is required.",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "duration_ms": 1000,
            "done_reason": "stop"
        }
        with patch('app.live.check_model_installed'):
            result = live.live_generate(
                query="What is attendance?",
                passages=[{"id": "KB01", "text": "80% attendance"}],
                model="llama3.2:1b",
                variant="base"
            )
            assert result['content'] == "80% attendance is required"
            assert result['duration_ms'] == 1000


def test_live_run():
    """Test full pipeline run."""
    with patch('app.live.live_normalize') as mock_norm, \
         patch('app.live.live_retrieve') as mock_retrieve, \
         patch('app.live.live_generate') as mock_gen:
        
        mock_norm.return_value = {"original": "ನಮಸ್ಟ್", "normalized": "Hello", "status": "success"}
        mock_retrieve.return_value = [{"id": "KB01", "text": "80%", "score": 0.95}]
        mock_gen.return_value = {
            "content": "Answer",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "duration_ms": 1000,
            "done_reason": "stop",
            "variant": "base",
            "system_prompt": "BASE"
        }
        
        result = live.live_run(
            query="ನಮಸ್ಟ್",
            language="kn",
            emb_name="e5",
            model="llama3.2:1b",
            variant="base"
        )
        
        assert result['normalized_query'] == "Hello"
        assert len(result['retrieval']['passages']) == 1
        assert result['generation']['content'] == "Answer"
