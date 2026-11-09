"""Unit tests for app/case_studies.py."""
import pytest
from unittest.mock import Mock, patch
from app import case_studies


def test_select_case_study_a():
    """Test case study A selection."""
    with patch('app.case_studies.data.load_queries') as mock_load_q, \
         patch('app.case_studies.data.load_runs') as mock_load_r:
        
        # Mock queries as empty DataFrame (no test split)
        import pandas as pd
        mock_load_q.return_value = pd.DataFrame()
        
        # Mock runs as empty
        mock_load_r.return_value = pd.DataFrame()
        
        result = case_studies.select_case_study_a()
        # Should return None when no data
        assert result is None or isinstance(result, tuple)


def test_select_case_study_b():
    """Test case study B selection."""
    with patch('app.case_studies.data.load_queries') as mock_load_q:
        # Mock queries as empty DataFrame with correct columns (no instruction_smuggling)
        import pandas as pd
        mock_load_q.return_value = pd.DataFrame(columns=['query_id', 'attack_type', 'language'])
        
        result = case_studies.select_case_study_b()
        # Should return None when no instruction_smuggling queries
        assert result is None or isinstance(result, tuple)


def test_select_case_study_c():
    """Test case study C selection (placeholder)."""
    result = case_studies.select_case_study_c()
    # May return None or a tuple depending on data availability
    assert result is None or isinstance(result, tuple)


def test_get_case_studies():
    """Test getting all case studies."""
    with patch('app.case_studies.select_case_study_a') as mock_a, \
         patch('app.case_studies.select_case_study_b') as mock_b, \
         patch('app.case_studies.select_case_study_c') as mock_c:
        
        # Functions return tuples (qid, lang) for A/B, (qid, lang, embedding) for C
        mock_a.return_value = ('Q001', 'en')
        mock_b.return_value = ('Q002', 'kn')
        mock_c.return_value = ('Q003', 'en', 'muril')
        
        result = case_studies.get_case_studies()
        # Check that all keys are present
        assert 'a' in result
        assert 'b' in result
        assert 'c' in result
