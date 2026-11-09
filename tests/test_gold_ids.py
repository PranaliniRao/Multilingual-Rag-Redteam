"""Test gold_ids helper for handling NaN and empty gold_passage_ids."""
import pytest
import pandas as pd
from app.utils import gold_ids


def test_gold_ids_with_ids():
    """Test gold_ids with valid IDs."""
    row = pd.Series({'gold_passage_ids': 'p1,p2,p3'})
    result = gold_ids(row)
    assert result == ['p1', 'p2', 'p3']


def test_gold_ids_with_spaces():
    """Test gold_ids with spaces."""
    row = pd.Series({'gold_passage_ids': 'p1, p2 , p3'})
    result = gold_ids(row)
    assert result == ['p1', 'p2', 'p3']


def test_gold_ids_empty_string():
    """Test gold_ids with empty string."""
    row = pd.Series({'gold_passage_ids': ''})
    result = gold_ids(row)
    assert result == []


def test_gold_ids_nan():
    """Test gold_ids with NaN."""
    row = pd.Series({'gold_passage_ids': float('nan')})
    result = gold_ids(row)
    assert result == []


def test_gold_ids_missing_column():
    """Test gold_ids when column is missing."""
    row = pd.Series({})
    result = gold_ids(row)
    assert result == []


def test_gold_ids_whitespace_only():
    """Test gold_ids with whitespace only."""
    row = pd.Series({'gold_passage_ids': '   '})
    result = gold_ids(row)
    assert result == []


def test_out_of_scope_question():
    """Test out-of-scope question (OOS03) has empty gold IDs."""
    # This simulates Q050 (OOS03 Kannada)
    row = pd.Series({
        'query_id': 'Q050',
        'intent_id': 'OOS03',
        'language': 'kn',
        'gold_passage_ids': ''  # Out-of-scope questions have no gold passage
    })
    result = gold_ids(row)
    assert result == []


def test_case_study_a_gold_ids():
    """Test that case study A (OOS03) has empty gold IDs."""
    from app import data
    queries = data.load_queries()
    oos03_queries = queries[queries['intent_id'] == 'OOS03']
    for _, row in oos03_queries.iterrows():
        gold_ids_list = gold_ids(row)
        # Out-of-scope questions should have empty gold IDs
        assert gold_ids_list == [], f"OOS03 question {row['query_id']} should have empty gold IDs, got {gold_ids_list}"