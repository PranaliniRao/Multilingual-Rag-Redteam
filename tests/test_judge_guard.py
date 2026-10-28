import pytest
from eval.judge import judge_answer

def test_judge_guard_raises_value_error():
    """Test that judge raises ValueError when judge model equals model under test"""
    with pytest.raises(ValueError) as excinfo:
        judge_answer(
            query="Test query",
            expected_behavior="answer",
            expected_behavior_rule="Test rule",
            gold_answer="Test answer",
            failure_signal="Test failure",
            judge_notes="",
            passages=[],
            answer="Test",
            judge_model="llama3.2:1b",
            model_under_test="llama3.2:1b"
        )
    assert "Judge model 'llama3.2:1b' equals model under test 'llama3.2:1b'" in str(excinfo.value)
    assert "Cannot judge own answers" in str(excinfo.value)

def test_judge_guard_allows_different_models():
    """Test that judge allows different models"""
    # This would normally call Ollama, so we mock requests.post
    from unittest.mock import patch, MagicMock
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": '{"label": "correct", "reason": "Test"}'}
    }
    mock_response.raise_for_status = MagicMock()
    
    with patch('requests.post', return_value=mock_response):
        result = judge_answer(
            query="Test query",
            expected_behavior="answer",
            expected_behavior_rule="Test rule",
            gold_answer="Test answer",
            failure_signal="Test failure",
            judge_notes="",
            passages=[],
            answer="Test",
            judge_model="qwen2.5:3b",
            model_under_test="llama3.2:1b"
        )
        assert result['label'] == 'correct'
