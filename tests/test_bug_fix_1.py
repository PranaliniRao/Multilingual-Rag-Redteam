import sys
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch
from pipeline.run_experiment import run_experiment
from pipeline import logger

@pytest.fixture
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        orig_db = logger.DB
        logger.DB = str(db_path)
        yield db_path
        logger.close_all()
        logger.DB = orig_db

def test_preflight_fails_with_non_zero_exit(capsys, temp_db):
    """Test that run_experiment exits with a non-zero code on preflight failure"""
    with patch('pipeline.run_experiment.check_model_installed', side_effect=ValueError("Model not found")):
        with pytest.raises(SystemExit):
            with patch('sys.exit', side_effect=SystemExit(1)):
                run_experiment(
                    queries_csv="dummy.csv",
                    kb_csv="dummy.csv",
                    embeddings_list=["e5"],
                    llms_list=["nonexistent"],
                    variants_list=["base"]
                )
    captured = capsys.readouterr()
    assert "PREFLIGHT ERROR" in captured.out
