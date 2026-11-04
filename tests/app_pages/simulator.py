"""Wrapper script for testing interactive_rag_simulator page via simulator.py."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.views import interactive_rag_simulator

interactive_rag_simulator.render()
