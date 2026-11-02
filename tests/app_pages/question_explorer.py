"""Wrapper script for testing question_explorer page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.views import question_explorer

question_explorer.render()
