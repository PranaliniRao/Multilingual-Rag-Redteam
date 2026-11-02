"""Test app startup with real database."""
import os
import tempfile
import pytest
from pathlib import Path

pytest.importorskip("streamlit")

import streamlit.testing.v1 as stv


def test_app_startup_real_db_subprocess():
    """Test app startup with real database in subprocess."""
    app_path = Path(__file__).parent.parent / "app" / "streamlit_app.py"
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    
    if not db_path.exists():
        pytest.skip("results/runs.db not found")
    
    temp_dir = tempfile.mkdtemp()
    
    old_cwd = os.getcwd()
    old_pythonpath = os.environ.get('PYTHONPATH', '')
    
    try:
        os.chdir(temp_dir)
        os.environ['PYTHONPATH'] = ''
        os.environ['CODEMIX_DB'] = str(db_path)
        
        result = stv.AppTest.from_file(str(app_path)).run()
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
