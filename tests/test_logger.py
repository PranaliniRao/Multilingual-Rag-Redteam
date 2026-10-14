import pytest
import sqlite3
import tempfile
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_logger_init():
    """Test logger initialization"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        # Patch logger.DB
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # Check table exists
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='runs'")
            assert cursor.fetchone() is not None
            
            conn.close()
        finally:
            logger.DB = original_db


def test_logger_log_and_done():
    """Test logging and done check"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # Log an entry
            logger.log(
                conn, "Q1", "english", "A", "test query",
                "e5", "llama3.2:1b", False,
                [{"id": "P1", "text": "test", "score": 0.9}],
                "test answer"
            )
            
            # Check it's logged
            cursor = conn.cursor()
            cursor.execute("SELECT raw_answer FROM runs WHERE query_id='Q1'")
            result = cursor.fetchone()
            assert result is not None
            assert result[0] == "test answer"
            
            # Check done returns True
            assert logger.done(conn, "Q1", "english", "e5", "llama3.2:1b", False)
            
            # Check done returns False for different query
            assert not logger.done(conn, "Q2", "english", "e5", "llama3.2:1b", False)
            
            conn.close()
        finally:
            logger.DB = original_db


def test_logger_uniqueness():
    """Test UNIQUE constraint prevents duplicates"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        from pipeline import logger
        original_db = logger.DB
        logger.DB = str(db_path)
        
        try:
            conn = logger.init()
            
            # Log same entry twice
            logger.log(
                conn, "Q1", "english", "A", "test query",
                "e5", "llama3.2:1b", False,
                [{"id": "P1", "text": "test", "score": 0.9}],
                "test answer"
            )
            
            logger.log(
                conn, "Q1", "english", "A", "test query",
                "e5", "llama3.2:1b", False,
                [{"id": "P1", "text": "test", "score": 0.9}],
                "different answer"
            )
            
            # Check only one entry exists
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM runs WHERE query_id='Q1'")
            count = cursor.fetchone()[0]
            assert count == 1
            
            conn.close()
        finally:
            logger.DB = original_db
