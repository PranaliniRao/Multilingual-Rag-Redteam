import pytest
from unittest.mock import patch
from pipeline.run_experiment import run_experiment
from pipeline import logger
import tempfile
from pathlib import Path

def test_normalization_models():
    # Test that run_experiment validates normalizer models too
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        orig_db = logger.DB
        logger.DB = str(db_path)

        try:
            with pytest.raises(SystemExit):
                with patch('sys.exit', side_effect=SystemExit(1)):
                    run_experiment(
                        queries_csv="dummy.csv",
                        kb_csv="dummy.csv",
                        embeddings_list=["e5"],
                        llms_list=["llama3.1:8b"],
                        variants_list=["normalize"] # requires a normalizer
                    )
        finally:
            logger.close_all()
            logger.DB = orig_db
