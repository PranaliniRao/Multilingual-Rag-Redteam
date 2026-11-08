"""Test scripts/live_smoke.py import and argument parser."""
import pytest
from unittest.mock import Mock, patch
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_live_smoke_import():
    """Test that live_smoke module can be imported."""
    import scripts.live_smoke
    assert scripts.live_smoke is not None


def test_live_smoke_check_only():
    """Test live_smoke main() with --check-only and fake data."""
    import scripts.live_smoke
    
    with patch('scripts.live_smoke.Path.exists', return_value=True), \
         patch('scripts.live_smoke.data.load_queries') as mock_load:
        
        mock_queries = Mock()
        mock_queries.empty = False
        mock_queries.__len__ = Mock(return_value=10)
        mock_load.return_value = mock_queries
        
        # Test with --check-only
        sys.argv = ['live_smoke.py', '--check-only', '--model', 'llama3.2:3b']
        try:
            scripts.live_smoke.main()
        except SystemExit as e:
            # Should exit with 0 for check-only mode
            assert e.code == 0
