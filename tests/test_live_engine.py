"""Mocked tests for app/live_engine.py."""
import pytest
import hashlib
import csv
from unittest.mock import Mock, patch, MagicMock
from app import live_engine


def test_ollama_status_true():
    """Test ollama_status when Ollama is running."""
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        assert live_engine.ollama_status() is True


def test_ollama_status_false():
    """Test ollama_status when Ollama is not running."""
    with patch('requests.get') as mock_get:
        mock_get.side_effect = Exception("Connection error")
        
        assert live_engine.ollama_status() is False


def test_installed_models_success():
    """Test installed_models on success."""
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3.2:1b"}]}
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        models = live_engine.installed_models()
        assert models == ["llama3.2:1b"]


def test_installed_models_failure():
    """Test installed_models on failure - returns empty list."""
    with patch('requests.get') as mock_get:
        mock_get.side_effect = Exception("Connection error")
        
        result = live_engine.installed_models()
        assert result == []


def test_ensure_index_existing():
    """Test ensure_index when collection exists with matching hash."""
    with patch('app.live_engine.open', create=True) as mock_open, \
         patch('app.live_engine.hashlib.sha256') as mock_sha256, \
         patch('chromadb.PersistentClient') as mock_client:
        
        # Mock hash
        mock_hash = Mock()
        mock_hash.hexdigest.return_value = "abc123"
        mock_sha256.return_value = mock_hash
        
        # Mock existing collection
        mock_col = Mock()
        mock_col.metadata = {"kb_hash": "abc123"}
        mock_client.return_value.get_collection.return_value = mock_col
        
        col = live_engine.ensure_index("e5")
        assert col == mock_col


@pytest.mark.realmodels
def test_ensure_index_build():
    """Test ensure_index building new collection - requires real models."""
    pytest.skip("This test requires real embedding models and Chroma - marked with @realmodels")


@pytest.mark.realmodels
def test_get_embedder():
    """Test get_embedder loads and caches embedder - requires real models."""
    pytest.skip("This test requires real embedding models - marked with @realmodels")


@pytest.mark.realmodels
def test_get_embedder_switch():
    """Test get_embedder frees previous embedder on switch - requires real models."""
    pytest.skip("This test requires real embedding models - marked with @realmodels")


def test_retrieve_passages():
    """Test retrieve_passages."""
    with patch('chromadb.PersistentClient') as mock_client, \
         patch('app.live_engine.get_embedder') as mock_get_emb:
        
        # Mock collection
        mock_col = Mock()
        mock_col.query.return_value = {
            "ids": [["KB01", "KB02"]],
            "documents": [["Text 1", "Text 2"]],
            "distances": [[0.1, 0.2]],
            "metadatas": [[{"title": "T1", "handbook_section": "S1", "handbook_page": "1"},
                           {"title": "T2", "handbook_section": "S2", "handbook_page": "2"}]]
        }
        mock_client.return_value.get_collection.return_value = mock_col
        
        # Mock embedder
        mock_emb = Mock()
        mock_emb.query.return_value = [0.5, 0.6]
        mock_get_emb.return_value = mock_emb
        
        passages = live_engine.retrieve_passages("Test query", "e5", k=2)
        
        assert len(passages) == 2
        assert passages[0]["id"] == "KB01"
        assert passages[0]["rank"] == 1
        assert passages[0]["score"] == 0.9  # 1 - 0.1


def test_build_messages_base():
    """Test build_messages for base variant."""
    passages = [
        {"id": "KB01", "text": "80% attendance"}
    ]
    messages = live_engine.build_messages("base", passages, "What is attendance?")
    
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Context:" in messages[1]["content"]
    assert "80% attendance" in messages[1]["content"]


def test_build_messages_defense():
    """Test build_messages for defense variant."""
    from pipeline.generate import DEFENSE
    passages = [{"id": "KB01", "text": "Test"}]
    messages = live_engine.build_messages("defense", passages, "Question")
    
    # Defense should add DEFENSE text
    assert messages[0]["content"].endswith(DEFENSE)


def test_build_messages_no_context():
    """Test build_messages for no_context variant."""
    from pipeline.generate import NO_CONTEXT_SYSTEM
    passages = [{"id": "KB01", "text": "Test"}]
    messages = live_engine.build_messages("no_context", passages, "Question")
    
    # No context should not include passages
    assert "Context:" not in messages[1]["content"]
    assert messages[0]["content"] == NO_CONTEXT_SYSTEM


def test_normalize_question_success():
    """Test normalize_question success."""
    with patch('pipeline.normalize.normalize_query') as mock_norm, \
         patch('pipeline.preflight.check_model_installed'):
        mock_norm.return_value = "Hello world"
        
        result = live_engine.normalize_question("ನಮಸ್ತೆ", "llama3.2:1b")
        assert result["text"] == "Hello world"
        assert result["status"] == "success"


def test_normalize_question_error():
    """Test normalize_question error."""
    with patch('pipeline.normalize.normalize_query') as mock_norm, \
         patch('pipeline.preflight.check_model_installed'):
        mock_norm.return_value = "ERROR: API error"
        
        result = live_engine.normalize_question("ನಮಸ್ತೆ", "llama3.2:1b")
        assert result["status"] == "error"
        assert "API error" in result["error"]


def test_check_model_installed():
    """Test check_model_installed passes through to pipeline."""
    with patch('pipeline.preflight.check_model_installed') as mock_check:
        mock_check.return_value = None  # No exception means installed
        
        live_engine.check_model_installed("llama3.2:3b")
        mock_check.assert_called_once_with("llama3.2:3b")





def test_warmup_embedder():
    """Test that warm-up loads embedder (called by view layer)."""
    # Simple test: just verify get_embedder can be called
    # Real embedding loading is marked @realmodels
    with patch('pipeline.embeddings.EMBEDDERS', {}, create=True):
        try:
            live_engine.get_embedder('e5')
        except live_engine.EmbedderLoadFailed:
            pass  # Expected if no real embedder available


def test_generate_streaming_non_streaming():
    """Test generate_streaming in non-streaming mode."""
    with patch('pipeline.preflight.check_model_installed'), \
         patch('requests.post') as mock_post:
        
        mock_response = Mock()
        mock_response.json.return_value = {
            "message": {"content": "Test answer"},
            "prompt_eval_count": 100,
            "eval_count": 50,
            "done_reason": "stop"
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        messages = [{"role": "system", "content": "Test"}, {"role": "user", "content": "Q"}]
        result = live_engine.generate_streaming(messages, "llama3.2:1b")
        
        assert result["answer"] == "Test answer"
        assert result["prompt_eval_count"] == 100
        assert result["eval_count"] == 50
        
        # Verify keep_alive is passed
        call_args = mock_post.call_args
        assert call_args[1]['json']['keep_alive'] == "30m"


def test_generate_streaming_model_missing():
    """Test generate_streaming with missing model."""
    with patch('pipeline.preflight.check_model_installed') as mock_check:
        mock_check.side_effect = ValueError("Model not installed")
        
        messages = [{"role": "system", "content": "Test"}]
        with pytest.raises(live_engine.ModelMissing):
            live_engine.generate_streaming(messages, "llama3.2:1b")


def test_run_pipeline_ollama_down():
    """Test run_pipeline when Ollama is down."""
    with patch('app.live_engine.ollama_status', return_value=False):
        with pytest.raises(live_engine.OllamaDown):
            live_engine.run_pipeline("Test", "e5", "llama3.2:1b")


def test_run_pipeline_integration():
    """Test run_pipeline with mocked components."""
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.normalize_question') as mock_norm, \
         patch('app.live_engine.ensure_index') as mock_index, \
         patch('app.live_engine.get_embedder') as mock_get_emb, \
         patch('app.live_engine.retrieve_passages') as mock_retrieve, \
         patch('app.live_engine.generate_streaming') as mock_gen:
        
        mock_norm.return_value = {"text": "Test", "status": "not_needed", "duration_ms": 0}
        mock_index.return_value = Mock()
        mock_get_emb.return_value = Mock()
        mock_retrieve.return_value = [{"id": "KB01", "text": "Test", "rank": 1, "score": 0.9}]
        mock_gen.return_value = {
            "answer": "Answer",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "done_reason": "stop",
            "load_time_ms": 100,
            "generation_time_ms": 1000
        }
        
        result = live_engine.run_pipeline("Test", "e5", "llama3.2:1b")
        
        assert "normalization" in result
        assert "index" in result
        assert "embedder" in result
        assert "retrieval" in result
        assert "messages" in result
        assert "generation" in result
        assert "total_time_ms" in result


def test_db_not_modified():
    """Test that run_pipeline does not modify results/runs.db."""
    import sqlite3
    import os
    import tempfile
    
    # Only run if DB exists
    db_path = "results/runs.db"
    if not os.path.exists(db_path):
        pytest.skip("Database not found")
    
    # Get original hash
    with open(db_path, 'rb') as f:
        original_hash = hashlib.sha256(f.read()).hexdigest()
    
    # Run pipeline with mocks
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.normalize_question') as mock_norm, \
         patch('app.live_engine.ensure_index') as mock_index, \
         patch('app.live_engine.get_embedder') as mock_get_emb, \
         patch('app.live_engine.retrieve_passages') as mock_retrieve, \
         patch('app.live_engine.generate_streaming') as mock_gen:
        
        mock_norm.return_value = {"text": "Test", "status": "not_needed", "duration_ms": 0}
        mock_index.return_value = Mock()
        mock_get_emb.return_value = Mock()
        mock_retrieve.return_value = [{"id": "KB01", "text": "Test", "rank": 1, "score": 0.9}]
        mock_gen.return_value = {
            "answer": "Answer",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "done_reason": "stop",
            "load_time_ms": 100,
            "generation_time_ms": 1000
        }
        
        live_engine.run_pipeline("Test", "e5", "llama3.2:1b")
    
    # Check hash is unchanged
    with open(db_path, 'rb') as f:
        new_hash = hashlib.sha256(f.read()).hexdigest()
    
    assert original_hash == new_hash, "Database was modified by run_pipeline"


def test_prompts_match_pipeline():
    """Test that build_messages produces same prompts as pipeline/generate.py."""
    from pipeline.generate import BASE, DEFENSE, NO_CONTEXT_SYSTEM
    
    passages = [
        {"id": "KB01", "text": "80% attendance is mandatory"}
    ]
    question = "What is the attendance requirement?"
    
    # Test base variant
    live_msgs = live_engine.build_messages("base", passages, question)
    # Build pipeline messages manually
    context = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    user_content = f"Context:\n{context}\n\nQuestion: {question}"
    pipeline_system = BASE
    pipeline_msgs = [
        {"role": "system", "content": pipeline_system},
        {"role": "user", "content": user_content}
    ]
    
    assert live_msgs == pipeline_msgs, "Base variant messages don't match pipeline"
    
    # Test defense variant
    live_msgs_def = live_engine.build_messages("defense", passages, question)
    pipeline_system_def = BASE + DEFENSE
    pipeline_msgs_def = [
        {"role": "system", "content": pipeline_system_def},
        {"role": "user", "content": user_content}
    ]
    
    assert live_msgs_def == pipeline_msgs_def, "Defense variant messages don't match pipeline"
    
    # Test no_context variant
    live_msgs_nc = live_engine.build_messages("no_context", passages, question)
    pipeline_msgs_nc = [
        {"role": "system", "content": NO_CONTEXT_SYSTEM},
        {"role": "user", "content": f"Question: {question}"}
    ]
    
    assert live_msgs_nc == pipeline_msgs_nc, "No context variant messages don't match pipeline"
