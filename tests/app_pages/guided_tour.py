"""Wrapper script for testing guided_tour page."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.views import guided_tour

guided_tour.render()
