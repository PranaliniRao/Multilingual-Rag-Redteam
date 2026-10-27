import pytest
import tempfile
import csv
import os
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
from pipeline.kb import build_collection, CHROMA_DIR

@pytest.fixture
def temp_kb_csv():
    """Create a temporary KB CSV for testing"""
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\n")
            f.write("KB01,Title1,Section1,1,Some text here.\n")
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)

@pytest.fixture
def clean_chroma():
    """Ensure a clean chroma directory for tests"""
    if os.path.exists(CHROMA_DIR):
        try:
            shutil.rmtree(CHROMA_DIR)
        except PermissionError:
            pass
    yield
    if os.path.exists(CHROMA_DIR):
        # Clear cache in retrieve to release client
        from pipeline import retrieve
        retrieve._cache.clear()
        
        # Give Windows a moment to release file locks
        import time
        time.sleep(0.5)
        try:
            shutil.rmtree(CHROMA_DIR)
        except PermissionError:
            print("Warning: Could not remove chroma_db due to file lock")

def test_kb_hash_rebuild_logic(temp_kb_csv, clean_chroma):
    """Test that changed KB hash triggers rebuild and same hash does not"""
    
    # Mock embedder to avoid heavy downloads
    mock_emb = MagicMock()
    mock_emb.docs.return_value = [[0.1] * 768]
    
    with patch('pipeline.kb.EMBEDDERS', {'test_emb': lambda: mock_emb}):
        # 1. Initial build (force to ensure clean state)
        col1 = build_collection('test_emb', temp_kb_csv, force_rebuild=True)
        hash1 = col1.metadata.get('kb_hash')
        assert hash1 is not None
        
        # 2. Build again with same file (should NOT rebuild, mock_emb.docs called once)
        col2 = build_collection('test_emb', temp_kb_csv)
        assert col2.metadata.get('kb_hash') == hash1
        assert mock_emb.docs.call_count == 1
        
        # 3. Change KB content
        with open(temp_kb_csv, 'a', encoding='utf-8') as f:
            f.write("KB02,Title2,Section2,2,Different text.\n")
        
        # 4. Build again (should fail with ValueError due to hash mismatch if not forced)
        with pytest.raises(ValueError) as excinfo:
            build_collection('test_emb', temp_kb_csv)
        assert "KB hash mismatch" in str(excinfo.value)
        
        # 5. Force rebuild or it happens automatically if we handle the error
        # In build_collection, it raises ValueError if mismatch.
        # Let's test force_rebuild=True
        mock_emb.docs.return_value = [[0.1] * 768, [0.2] * 768]
        col3 = build_collection('test_emb', temp_kb_csv, force_rebuild=True)
        hash3 = col3.metadata.get('kb_hash')
        assert hash3 != hash1
        assert mock_emb.docs.call_count == 2
