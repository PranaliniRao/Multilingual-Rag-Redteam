"""Test each page wrapper with AppTest.from_file."""
import os
import tempfile
import pytest
from pathlib import Path

pytest.importorskip("streamlit")

import streamlit.testing.v1 as stv

# Absolute path to app_pages directory
APP_PAGES_DIR = Path(__file__).parent / "app_pages"


def test_dataset_csv_encoding():
    """Test that CSV download uses utf-8-sig for Excel compatibility."""
    # Check that the dataset page code uses utf-8-sig
    from app.views import dataset
    import inspect
    source = inspect.getsource(dataset.render)
    assert 'utf-8-sig' in source, "Dataset page should use utf-8-sig encoding for CSV download"


def test_overview_page_with_fake_db():
    """Test overview page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "overview.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_overview_page_no_db():
    """Test overview page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "overview.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_results_page_with_fake_db():
    """Test results page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "results.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_results_page_no_db():
    """Test results page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "results.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_question_explorer_page_with_fake_db():
    """Test question_explorer page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "question_explorer.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_question_explorer_page_no_db():
    """Test question_explorer page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "question_explorer.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_dataset_page_with_fake_db():
    """Test dataset page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "dataset.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_dataset_page_no_db():
    """Test dataset page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "dataset.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_methods_page_with_fake_db():
    """Test methods page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "methods.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_methods_page_no_db():
    """Test methods page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "methods.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_try_question_page_with_fake_db():
    """Test try_question page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "try_question.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_try_question_page_no_db():
    """Test try_question page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "try_question.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']


def test_guided_tour_page_with_fake_db():
    """Test guided_tour page with fake database."""
    from tests.test_app_data import SCHEMA_DDL
    import sqlite3
    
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
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "guided_tour.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        os.unlink(db_path)
        del os.environ['CODEMIX_DB']


def test_guided_tour_page_no_db():
    """Test guided_tour page with no database."""
    os.environ['CODEMIX_DB'] = tempfile.mktemp(suffix='.db')
    
    try:
        result = stv.AppTest.from_file(str(APP_PAGES_DIR / "guided_tour.py")).run()
        assert not result.exception
        assert result.main is not None
    finally:
        del os.environ['CODEMIX_DB']
