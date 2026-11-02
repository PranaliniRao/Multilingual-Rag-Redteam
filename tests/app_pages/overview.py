"""Wrapper script for testing overview page."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.views import overview

overview.render()
