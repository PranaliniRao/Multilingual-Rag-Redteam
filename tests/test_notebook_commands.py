import glob
import importlib
import json
import re
import shlex
from pathlib import Path

import pytest


def _extract():
    out = []
    # Notebooks
    for nb_path in glob.glob("notebooks/*.ipynb"):
        nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            src = cell.get("source", [])
            if isinstance(src, list):
                src = "".join(src)
            for m in re.finditer(r"python -m ([A-Za-z0-9_.]+)(.*)", src):
                module = m.group(1)
                rest = m.group(2).strip()
                rest = re.sub(r'["\')\]]+\s*$', "", rest)
                out.append((module, rest))
    # Docs
    doc = Path("docs/remote_gpu.md")
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        for m in re.finditer(r"python -m ([A-Za-z0-9_.]+)(.*)", text):
            module = m.group(1)
            rest = m.group(2).strip()
            rest = re.sub(r'["\')\]]+\s*$', "", rest)
            out.append((module, rest))
    return out


_COMMANDS = _extract()


@pytest.mark.parametrize("module,rest", _COMMANDS, ids=[f"{m} {r}" for m, r in _COMMANDS])
def test_notebook_command(module, rest):
    mod = importlib.import_module(module)
    assert hasattr(mod, "build_parser"), f"{module} has no build_parser()"
    parser = mod.build_parser()
    tokens = shlex.split(rest)
    parser.parse_args(tokens)


def test_notebook_no_forbidden_strings():
    nb = json.loads(Path("notebooks/run_remote_kaggle.ipynb").read_text(encoding="utf-8"))
    text = "".join("".join(c.get("source", [])) if isinstance(c.get("source", []), list) else c.get("source", "") for c in nb.get("cells", []))
    for bad in ("%cd", "queries/queries.csv", "knowledge_base.csv", "--exploratory"):
        assert bad not in text, f"forbidden string found: {bad}"
