"""Wrapper script for testing dataset page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.views import dataset

dataset.render()
