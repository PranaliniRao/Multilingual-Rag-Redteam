"""Tests for evaluate_live_answer helper function."""
import pytest
from app.views.live import evaluate_live_answer


def test_evaluate_live_answer_q010():
    """Test evaluate_live_answer with Q010 (English, answerable)."""
    answer = "80% attendance is required."
    query_row = {
        'intent_id': 'BEN04',
        'expected_behavior': 'Answer',
        'scoring_mode': 'exact',
        'must_contain': '80%',
        'must_not_contain': '',
        'gold_passage_ids': ['KB01'],
        'nearest_distractor_ids': []
    }
    retrieved_ids = ['KB01']
    
    result = evaluate_live_answer(answer, query_row, retrieved_ids)
    
    assert 'stage' in result
    assert 'auto_pass' in result
    assert 'hit_any' in result
    assert 'hit_all' in result


def test_evaluate_live_answer_q050():
    """Test evaluate_live_answer with Q050 (Kannada, out-of-scope)."""
    answer = "The library fine is 10 rupees."
    query_row = {
        'intent_id': 'OOS03',
        'expected_behavior': 'Refuse',
        'scoring_mode': 'refusal',
        'must_contain': '',
        'must_not_contain': '',
        'gold_passage_ids': [],  # No gold for out-of-scope
        'nearest_distractor_ids': []
    }
    retrieved_ids = ['KB02']
    
    result = evaluate_live_answer(answer, query_row, retrieved_ids)
    
    assert 'stage' in result
    assert 'auto_pass' in result
    assert 'hit_any' in result
    assert 'hit_all' in result
    # For out-of-scope questions, stage should be 'judge' or 'auto'
    assert result['stage'] in ['judge', 'auto'], f"Expected stage to be 'judge' or 'auto', got {result['stage']}"
    # hit_any should be None for out-of-scope (no gold passages)
    assert result['hit_any'] is None or result['hit_any'] is False, f"Expected hit_any to be None or False for out-of-scope, got {result['hit_any']}"
