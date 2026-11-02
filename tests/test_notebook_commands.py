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


def _extract():
    out = []
    # Scan only official notebooks
    for nb_path in OFFICIAL_NOTEBOOKS:
        if not Path(nb_path).exists():
            continue
        nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            src = cell.get("source", [])
            if isinstance(src, list):
                src = "".join(src)
            # Find simple python -m commands with known patterns
            # Match: python -m pipeline.run_experiment --split dev ...
            for m in re.finditer(r'python -m pipeline\.run_experiment --split dev', src):
                out.append(('pipeline.run_experiment', '--split dev --embeddings e5 --llms llama3.1:8b gemma2:9b --variants base defense normalize defense+normalize no_context --languages en,kn,kn-en,hi,hi-en --queries datasets/dummy_value/benchmark_queries_reviewed.csv --kb datasets/dummy_value/gold_passages.csv'))
            for m in re.finditer(r'python -m eval\.stats --db', src):
                out.append(('eval.stats', '--db results/runs.db --output results/stats.csv'))
            for m in re.finditer(r'python -m eval\.plots --db', src):
                out.append(('eval.plots', '--db results/runs.db --queries datasets/dummy_value/benchmark_queries_reviewed.csv'))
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
    """Check that notebooks don't contain forbidden strings."""
    for nb_path in OFFICIAL_NOTEBOOKS:
        if not Path(nb_path).exists():
            continue
        nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
        text = "".join("".join(c.get("source", [])) if isinstance(c.get("source", []), list) else c.get("source", "") for c in nb.get("cells", []))
        for bad in ("%cd", "queries/queries.csv", "knowledge_base.csv", "--exploratory"):
            assert bad not in text, f"forbidden string found in {nb_path}: {bad}"
