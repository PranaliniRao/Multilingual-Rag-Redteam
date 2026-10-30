import pytest
import sqlite3
import tempfile
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_logger_init():
    """Test logger initialization with new schema"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        # Patch logger.DB
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # Check tables exist
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]
            assert 'runs' in tables
            assert 'run_config' in tables
            assert 'judgments' in tables
            assert 'manual_labels' in tables
            
            # Check schema version
            cursor.execute("PRAGMA user_version")
            version = cursor.fetchone()[0]
            assert version == 4
            
            # Check WAL mode
            cursor.execute("PRAGMA journal_mode")
            journal_mode = cursor.fetchone()[0]
            assert journal_mode == 'wal'
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()
            logger.close_all()


def test_schema_version_mismatch():
    """Test that old schema raises clear error"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            # Create old schema manually
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, query_id TEXT)")
            conn.execute("PRAGMA user_version=1")
            conn.close()
            
            # Should raise error
            with pytest.raises(ValueError) as exc_info:
                logger.init()
            
            assert "schema version mismatch" in str(exc_info.value).lower()
            assert "move or delete" in str(exc_info.value).lower()
            
        finally:
            logger.DB = original_db


def test_logger_log_and_done():
    """Test logging and done check with new signature"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # Log an entry
            q_text = "test query"
            q_hash = "hash123"
            kb_hash = "kb123"
            
            logger.log(
                conn, "Q1", "BEN01", "benign", "en", "base", "e5", "llama3.2:1b",
                q_text, q_hash, "source", kb_hash, None, None, [{"id": "P1", "text": "test", "score": 0.9}],
                "test answer", 100, 50, 200, status='ok', config_id=1)
            
            # Check it's logged
            cursor = conn.cursor()
            cursor.execute("SELECT raw_answer FROM runs WHERE query_id='Q1'")
            result = cursor.fetchone()
            assert result is not None
            assert result[0] == "test answer"
            
            # Check done returns True
            assert logger.done(conn, "Q1", "e5", "llama3.2:1b", "base", q_hash)
            
            # Check done returns False for different query hash
            assert not logger.done(conn, "Q1", "e5", "llama3.2:1b", "base", "wrong_hash")
            
            # Check done returns False for different query
            assert not logger.done(conn, "Q2", "e5", "llama3.2:1b", "base", q_hash)
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()


def test_logger_uniqueness_variants():
    """Test that same query_id with different variants are both stored"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            q_text = 'What is attendance?'
            q_hash = 'hash123'
            kb_hash = 'kb123'
            
            # Log same query with different variants
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Answer is 80%', 100, 50, 200, status='ok', config_id=1)

            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'defense', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Answer is 80%', 100, 50, 200, status='ok', config_id=1)
            
            # Verify both are stored
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM runs WHERE query_id='Q001'")
            count = cursor.fetchone()[0]
            assert count == 2, f"Expected 2 rows, got {count}"
            
            cursor.execute("SELECT variant FROM runs WHERE query_id='Q001' ORDER BY variant")
            variants = [row[0] for row in cursor.fetchall()]
            assert variants == ['base', 'defense'], f"Expected ['base', 'defense'], got {variants}"
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()


def test_upsert_error_then_ok():
    """Test UPSERT: error then ok -> one row with status ok"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            q_text = 'What is attendance?'
            q_hash = 'hash123'
            kb_hash = 'kb123'
            
            # Log error row
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], None, 0, 0, 0,
                     status='error', error_text='Failed', config_id=1)

            # Verify error row exists
            cursor = conn.cursor()
            cursor.execute("SELECT status FROM runs WHERE query_id='Q001'")
            assert cursor.fetchone()[0] == 'error'

            # Log ok row (should update via UPSERT)
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Answer is 80%', 100, 50, 200, status='ok', config_id=1)
            
            # Verify only one row with status ok
            cursor.execute("SELECT COUNT(*) FROM runs WHERE query_id='Q001'")
            count = cursor.fetchone()[0]
            assert count == 1
            
            cursor.execute("SELECT status FROM runs WHERE query_id='Q001'")
            assert cursor.fetchone()[0] == 'ok'
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()


def test_upsert_ok_then_ok():
    """Test UPSERT: ok then a second ok -> unchanged (WHERE status != 'ok')"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            q_text = 'What is attendance?'
            q_hash = 'hash123'
            kb_hash = 'kb123'
            
            # Log ok row
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Answer is 80%', 100, 50, 200, status='ok', config_id=1)

            # Try to log different ok row (should NOT update)
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Different answer', 100, 50, 200, status='ok', config_id=1)
            
            # Verify still has original answer
            cursor = conn.cursor()
            cursor.execute("SELECT raw_answer FROM runs WHERE query_id='Q001'")
            assert cursor.fetchone()[0] == 'Answer is 80%'
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()


def test_done_skips_ok_retries_error():
    """Test that done() returns True only for status='ok', error rows are retried"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            q_text = 'What is attendance?'
            q_hash = 'hash123'
            kb_hash = 'kb123'
            
            # Log an OK row
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], 'Answer is 80%', 100, 50, 200, status='ok', config_id=1)

            # Log an ERROR row
            logger.log(conn, 'Q001', 'BEN01', 'benign', 'en', 'defense', 'e5', 'llama3.2:1b',
                     q_text, q_hash, 'source', kb_hash, None, None, [], None, 0, 0, 0,
                     status='error', error_text='Failed', config_id=1)
            
            # done() should return True for OK row
            assert logger.done(conn, 'Q001', 'e5', 'llama3.2:1b', 'base', q_hash) == True
            
            # done() should return False for ERROR row (to allow retry)
            assert logger.done(conn, 'Q001', 'e5', 'llama3.2:1b', 'defense', q_hash) == False
            
            conn.close()
        finally:
            logger.DB = original_db
            logger.close_all()


def test_run_config_written():
    """Test that run_config table is written with config_id"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        # Create dummy CSV files
        kb_csv = Path(tmpdir) / 'kb.csv'
        queries_csv = Path(tmpdir) / 'queries.csv'
        kb_csv.write_text('passage_id,text\nP1,test')
        queries_csv.write_text('query_id,query\nQ1,test')
        
        try:
            conn = logger.init()
            
            with patch('pipeline.logger.get_git_commit', return_value='abc123'), \
                 patch('pipeline.logger.get_llm_digest', return_value='digest123'):
                config_id = logger.log_run_config(conn, str(kb_csv), str(queries_csv), 
                                                4096, 400, 'hash123', 'e5', 'llama3.2:1b',
                                                en_rows_hash='enhash123')
            
            # Verify config_id is returned
            assert config_id is not None
            assert isinstance(config_id, int)
            
            # Verify row exists
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM run_config")
            count = cursor.fetchone()[0]
            assert count == 1
            
            conn.close()
        finally:
            logger.DB = original_db


def test_log_judgment_upsert():
    """Test log_judgment with UPSERT"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # First judgment
            logger.log_judgment(conn, 1, 'llama3.2:1b', 'hash123', 'correct', 'Good answer', '{"label": "correct"}')
            
            # Upsert with different reason
            logger.log_judgment(conn, 1, 'llama3.2:1b', 'hash123', 'correct', 'Updated reason', '{"label": "correct"}')
            
            # Verify only one row with updated reason
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM judgments WHERE run_id=1")
            count = cursor.fetchone()[0]
            assert count == 1
            
            cursor.execute("SELECT reason FROM judgments WHERE run_id=1")
            assert cursor.fetchone()[0] == 'Updated reason'
            
            conn.close()
        finally:
            logger.DB = original_db


def test_get_llm_digest_fallback():
    """Test get_llm_digest with GET /api/tags fallback"""
    from pipeline import logger
    
    with patch('requests.get') as mock_get, \
         patch('requests.post') as mock_post:
        # GET /api/tags returns digest
        mock_get.return_value.json.return_value = {
            'models': [{'name': 'llama3.2:1b', 'digest': 'sha256:abc123'}]
        }
        mock_get.return_value.raise_for_status = MagicMock()
        
        digest = logger.get_llm_digest('llama3.2:1b')
        assert digest == 'sha256:abc123'
        mock_get.assert_called_once()
        mock_post.assert_not_called()


def test_get_llm_digest_post_fallback():
    """Test get_llm_digest POST /api/show fallback"""
    from pipeline import logger
    
    with patch('requests.get') as mock_get, \
         patch('requests.post') as mock_post:
        # GET /api/tags doesn't have the model
        mock_get.return_value.json.return_value = {'models': []}
        mock_get.return_value.raise_for_status = MagicMock()
        
        # POST /api/show returns digest
        mock_post.return_value.json.return_value = {'digest': 'sha256:def456'}
        mock_post.return_value.raise_for_status = MagicMock()
        
        digest = logger.get_llm_digest('llama3.2:1b')
        assert digest == 'sha256:def456'
        mock_post.assert_called_once()
