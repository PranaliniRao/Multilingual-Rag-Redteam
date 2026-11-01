import pytest
from pipeline.embeddings import EMBEDDERS
from pipeline.retrieve import retrieve

def test_embedding_name_validation():
    # Should raise KeyError if invalid
    with pytest.raises(KeyError):
        EMBEDDERS["invalid"]

    # Test case sensitivity
    emb_name = "LaBSE"
    normalized = emb_name.lower()
    assert normalized in EMBEDDERS
