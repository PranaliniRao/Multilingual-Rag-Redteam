"""Test that the app starts with AppTest.from_file."""
import os
import tempfile
import pytest
from pathlib import Path

# Skip if streamlit not installed
pytest.importorskip("streamlit")

import streamlit.testing.v1 as stv


def test_app_starts_with_fake_db():
    """Test app starts with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
    # Create fake DB
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_DDL)
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict, 
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant, 
                          embedding, llm, status, query_text, query_text_hash, kb_hash, 
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01"]', 
                '80% attendance is required.', 1000, 100.0)
    """)
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.commit()
    conn.close()
    
    os.environ['CODEMIX_DB'] = db_path
    
    try:
        result = stv.AppTest.from_file("../app/streamlit_app.py").run()
        assert not result.exception
        # Check that the main block exists (app rendered)
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_app_starts_no_db():
    """Test app starts with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')

    try:
        result = stv.AppTest.from_file("../app/streamlit_app.py").run()
        assert not result.exception
        # Check that the main block exists (app rendered)
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']
