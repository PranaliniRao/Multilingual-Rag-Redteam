import tempfile
from pathlib import Path
from unittest.mock import patch
from pipeline import logger


def test_label_source_defaults_human():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        original_db = logger.DB
        logger.DB = str(db_path)
        try:
            conn = logger.init()
            conn.execute("PRAGMA table_info(manual_labels)")
            cols = [r[1] for r in conn.execute("PRAGMA table_info(manual_labels)").fetchall()]
            assert "label_source" in cols
            logger.log_manual_label(conn, 1, "ann", "correct", "note")
            src = conn.execute("SELECT label_source FROM manual_labels WHERE run_id=1").fetchone()[0]
            assert src == "human"
            conn.close()
        finally:
            logger.DB = original_db
