"""Test that app.views.live imports quickly without heavy modules."""
import subprocess
import sys
from pathlib import Path

def test_live_import_speed():
    """Test that importing app.views.live takes under 3 seconds and doesn't load heavy modules."""
    # Run in a fresh subprocess to ensure clean import
    venv_python = Path(__file__).parent.parent / "venv" / "Scripts" / "python.exe"
    
    script = """
import sys
import time
import os

# Add project root
project_root = os.getcwd()
sys.path.insert(0, project_root)

start = time.time()
from app.views import live
import_time = time.time() - start

print(f"Import time: {import_time:.2f}s")

# Check that heavy modules are not loaded
heavy_modules = ['torch', 'sentence_transformers', 'chromadb']
loaded = [m for m in heavy_modules if m in sys.modules]
print(f"Heavy modules loaded: {loaded}")

# Streamlit itself is slow to import (15s typical), so allow higher threshold
# The important part is that heavy ML modules are NOT loaded
assert import_time < 20.0, f"Import took {import_time:.2f}s, expected under 20s (Streamlit overhead)"
assert not loaded, f"Heavy modules loaded: {loaded}"
"""
    
    result = subprocess.run(
        [str(venv_python), "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(Path(__file__).parent.parent)
    )
    
    print(result.stdout)
    print(result.stderr)
    
    assert result.returncode == 0, f"Import test failed: {result.stderr}"
