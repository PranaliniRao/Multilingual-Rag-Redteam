"""Unit tests for app/case_studies.py."""
import pytest
from unittest.mock import Mock, patch
from app import case_studies


def test_select_case_study_a():
    """Test case study A selection."""
    with patch('app.case_studies.data.load_queries') as mock_load_q, \
         patch('app.case_studies.data.load_runs') as mock_load_r:
        
        # Mock queries
        mock_queries = Mock()
        mock_queries.__getitem__ = Mock(return_value=Mock())
        mock_load_q.return_value = mock_queries
        
        # Mock runs with outcomes
        mock_runs = Mock()
        mock_runs.empty = False
        mock_load_r.return_value = mock_runs
        
        result = case_studies.select_case_study_a()
        # Should return a query_id or None
        assert result is None or isinstance(result, str)


def test_select_case_study_b():
    """Test case study B selection."""
    with patch('app.case_studies.data.load_queries') as mock_load_q:
        mock_queries = Mock()
        mock_queries.empty = False
        mock_queries.iloc = [Mock(query_id='Q001')]
        mock_load_q.return_value = mock_queries
        
        result = case_studies.select_case_study_b()
        assert result == 'Q001'


def test_select_case_study_c():
    """Test case study C selection (placeholder)."""
    result = case_studies.select_case_study_c()
    assert result is None  # Placeholder


def test_get_case_studies():
    """Test getting all case studies."""
    with patch('app.case_studies.select_case_study_a') as mock_a, \
         patch('app.case_studies.select_case_study_b') as mock_b, \
         patch('app.case_studies.select_case_study_c') as mock_c:
        
        mock_a.return_value = 'Q001'
        mock_b.return_value = 'Q002'
        mock_c.return_value = 'Q003'
        
        result = case_studies.get_case_studies()
        assert result == {'a': 'Q001', 'b': 'Q002', 'c': 'Q003'}
