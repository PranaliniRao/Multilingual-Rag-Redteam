"""Wrapper script for testing methods page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.views import methods

methods.render()
