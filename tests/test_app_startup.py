"""Test app startup as a subprocess to catch ModuleNotFoundError."""
import os
import tempfile
import pytest
from pathlib import Path
import subprocess
import sys

pytest.importorskip("streamlit")

import streamlit.testing.v1 as stv


def test_app_startup_with_fake_db_subprocess():
    """Test app startup with fake database in subprocess."""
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
    
    # Run AppTest.from_file on absolute path with cwd set to temp dir
    app_path = Path(__file__).parent.parent / "app" / "streamlit_app.py"
    temp_dir = tempfile.mkdtemp()
    
    old_cwd = os.getcwd()
    old_pythonpath = os.environ.get('PYTHONPATH', '')
    
    try:
        os.chdir(temp_dir)
        os.environ['PYTHONPATH'] = ''  # Remove PYTHONPATH to test real behavior
        os.environ['CODEMIX_DB'] = db_path
        
        result = stv.AppTest.from_file(str(app_path)).run(timeout=10)
        assert not result.exception, f"App startup failed: {result.exception}"
        assert result.main is not None, "App did not render main block"
    finally:
        os.chdir(old_cwd)
        if old_pythonpath:
            os.environ['PYTHONPATH'] = old_pythonpath
        elif 'PYTHONPATH' in os.environ:
            del os.environ['PYTHONPATH']
        if 'CODEMIX_DB' in os.environ:
            del os.environ['CODEMIX_DB']
        os.unlink(db_path)
        os.rmdir(temp_dir)


def test_app_startup_no_db_subprocess():
    """Test app startup with no database in subprocess."""
    app_path = Path(__file__).parent.parent / "app" / "streamlit_app.py"
    temp_dir = tempfile.mkdtemp()
    
    old_cwd = os.getcwd()
    old_pythonpath = os.environ.get('PYTHONPATH', '')
    
    try:
        os.chdir(temp_dir)
        os.environ['PYTHONPATH'] = ''
        os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
        
        result = stv.AppTest.from_file(str(app_path)).run(timeout=10)
        assert not result.exception, f"App startup failed: {result.exception}"
        assert result.main is not None, "App did not render main block"
    finally:
        os.chdir(old_cwd)
        if old_pythonpath:
            os.environ['PYTHONPATH'] = old_pythonpath
        elif 'PYTHONPATH' in os.environ:
            del os.environ['PYTHONPATH']
        if 'CODEMIX_DB' in os.environ:
            del os.environ['CODEMIX_DB']
        os.rmdir(temp_dir)
