"""Streamlit smoke tests for all pages (mocked, no real models or network)."""
import os
import tempfile
import pytest
from pathlib import Path
import sys

# Skip if streamlit not installed
pytest.importorskip("streamlit")


# Set up fake DB path for tests
os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')


def test_overview_page_imports():
    """Test Overview page imports without error."""
    from app.views import overview
    assert overview.render is not None


def test_results_page_imports():
    """Test Results page imports without error."""
    from app.views import results
    assert results.render is not None


def test_question_explorer_page_imports():
    """Test Question Explorer page imports without error."""
    from app.views import question_explorer
    assert question_explorer.render is not None


def test_dataset_page_imports():
    """Test Dataset page imports without error."""
    from app.views import dataset
    assert dataset.render is not None


def test_methods_page_imports():
    """Test Methods page imports without error."""
    from app.views import methods
    assert methods.render is not None
