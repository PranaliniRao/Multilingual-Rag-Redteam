import pytest
import tempfile
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_validate_dataset_with_real_data():
    """Test validator with real dataset"""
    from eval.validate_dataset import main as validate_main
    
    # The validator will use the actual kb/knowledge_base.csv and queries/queries.csv
    # If they don't exist or have issues, the test will fail - that's intentional
    try:
        validate_main()
    except SystemExit as e:
        # Validator exits with code 1 on errors
        assert e.code == 0, "Validator found errors in dataset"
