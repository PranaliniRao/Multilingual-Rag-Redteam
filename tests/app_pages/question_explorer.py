"""Wrapper script for testing question_explorer page."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.views import question_explorer

question_explorer.render()
