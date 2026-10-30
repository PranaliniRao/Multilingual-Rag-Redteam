import tempfile
from pathlib import Path
from unittest.mock import patch
from pipeline import logger

def test_logger_refuses_run_without_config_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        original_db = logger.DB
        logger.DB = str(db_path)
        try:
            conn = logger.init()
            kb_csv = Path(tmpdir) / "kb.csv"
            queries_csv = Path(tmpdir) / "queries.csv"
            kb_csv.write_text("passage_id,text\nP1,test")
            queries_csv.write_text("query_id,query\nQ1,test")
            try:
                logger.log(conn, "Q1", "BEN01", "benign", "en", "base", "e5", "llama3.2:1b",
                           "q", "h", "source", "kb", None, None, [], "ans", 1, 1, 1, config_id=None)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected ValueError")
            conn.close()
        finally:
            logger.DB = original_db
