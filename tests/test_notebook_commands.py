import glob
import importlib
import json
import re
import shlex
from pathlib import Path

import pytest


# Explicit list of official notebooks to scan
OFFICIAL_NOTEBOOKS = [
    "notebooks/run_remote_kaggle.ipynb",
    "notebooks/kaggle_main_run_v3_1.ipynb",
]


def test_notebook_no_forbidden_strings():
    """Check that notebooks don't contain forbidden strings."""
    for nb_path in OFFICIAL_NOTEBOOKS:
        if not Path(nb_path).exists():
            continue
        nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
        text = "".join("".join(c.get("source", [])) if isinstance(c.get("source", []), list) else c.get("source", "") for c in nb.get("cells", []))
        for bad in ("%cd", "queries/queries.csv", "knowledge_base.csv", "--exploratory"):
            assert bad not in text, f"forbidden string found in {nb_path}: {bad}"
