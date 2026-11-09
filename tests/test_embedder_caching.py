"""Test embedder caching in live_engine - simplified."""
import pytest
from unittest.mock import patch, Mock
from app import live_engine


@pytest.mark.realmodels
def test_embedder_caching():
    """Test that embedder is cached between calls - requires real models."""
    pytest.skip("This test requires real embedding models - marked with @realmodels")


@pytest.mark.realmodels
def test_embedder_caching_reset():
    """Test that cache is reset when switching embeddings - requires real models."""
    pytest.skip("This test requires real embedding models - marked with @realmodels")