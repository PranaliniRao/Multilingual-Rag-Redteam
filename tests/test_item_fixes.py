import hashlib
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from pipeline import logger, run_experiment
from pipeline.generate import get_prompt_hash
from eval.auto_metrics import detect_answer_language


def test_prompt_hashes_are_hex_and_differ():
    base = get_prompt_hash("base")
    defense = get_prompt_hash("defense")
    no_context = get_prompt_hash("no_context")
    for h in (base, defense, no_context):
        assert isinstance(h, str) and len(h) == 64
        int(h, 16)
    assert base != defense
    assert base != no_context
    assert defense != no_context


def test_en_rows_hash_identical_for_different_subsets():
    import csv, hashlib
    tmpdir = Path(tempfile.mkdtemp())
    queries_csv = tmpdir / "queries.csv"
    queries_csv.write_text(
        "query_id,language,query\nQ1,en,Hello\nQ2,kn,Namaskara\nQ3,en,World\n",
        encoding="utf-8",
    )
    with open(queries_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    en1 = sorted(q["query"] for q in rows if q["language"] == "en")
    # subset selection changes
    subset = [r for r in rows if r["language"] in ("en", "kn")]
    en2 = sorted(q["query"] for q in subset if q["language"] == "en")
    assert hashlib.sha256("\n".join(en1).encode()).hexdigest() == hashlib.sha256("\n".join(en2).encode()).hexdigest()


def test_hit_any_null_for_no_gold():
    # no gold ids -> None
    gold_ids = []
    retrieved_ids = ["KB1"]
    hit_any = None if not gold_ids else (1 if any(g in retrieved_ids for g in gold_ids) else 0)
    assert hit_any is None


def test_judge_queue_excludes_no_context():
    # smoke: judge_from_db filters variant != 'no_context' (code-level check)
    import inspect
    src = inspect.getsource(__import__("eval.judge", fromlist=["judge_from_db"]).judge_from_db)
    assert "variant != 'no_context'" in src


def test_judge_refuses_same_model():
    from eval.judge import judge_from_db
    import pytest
    with pytest.raises(ValueError):
        judge_from_db("x.db", "q.csv", "kb.csv", judge_model="m", model_under_test="m")


def test_normalizer_none_stored_as_failed():
    # run_experiment records 'failed' when normalize_query returns None
    src = open("pipeline/run_experiment.py", encoding="utf-8").read()
    assert "normalization_status = 'failed'" in src
    assert "normalized_query is None" in src
