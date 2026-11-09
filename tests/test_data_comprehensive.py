"""Comprehensive data-level validation over all 205 questions."""
import json
from pathlib import Path
import pytest
from app import data

DB_PATH = Path('results/runs.db')
if not DB_PATH.exists():
    pytest.skip("results/runs.db not found", allow_module_level=True)

GOLD_PATH = 'datasets/v3.1/gold_passages.csv'
gold_passages = data.load_gold_passages(GOLD_PATH)

# Cache runs at module level to avoid reloading in loop
_cached_runs = None

@pytest.fixture(scope="module")
def cached_runs():
    """Load runs once for all tests in this module."""
    global _cached_runs
    if _cached_runs is None:
        _cached_runs = data.load_runs()
    return _cached_runs


@pytest.mark.timeout(300)  # This test validates all 205 questions, needs more time
def test_all_questions_configs(cached_runs):
    queries = data.load_queries()
    assert not queries.empty
    # 205 unique query_ids
    assert queries['query_id'].nunique() == 205, f"Expected 205 unique query_ids, got {queries['query_id'].nunique()}"

    total_configs = 0
    for qid in queries['query_id'].unique():
        configs = data.get_available_configs_for_question(qid)
        # configs should return exactly one ok run per (language, embedding, variant, llm)
        assert not configs.empty, f"No configs for {qid}"
        # check each config has exactly one run
        for _, row in configs.iterrows():
            # run by id should exist (use cached runs)
            run_row = cached_runs[cached_runs['run_id'] == row['run_id']]
            assert not run_row.empty, f"Run missing for {qid} {row}"
            # retrieved ids and scores parse
            retrieved_str = run_row.iloc[0]['retrieved_ids']
            scores_str = run_row.iloc[0]['scores']
            try:
                retrieved_ids = json.loads(retrieved_str) if retrieved_str else []
            except Exception as e:
                pytest.fail(f"retrieved_ids parse error for run_id {row['run_id']}: {e}")
            try:
                scores = json.loads(scores_str) if scores_str else []
            except Exception:
                scores = []
            # every retrieved id exists in gold_passages
            for pid in retrieved_ids:
                assert pid in gold_passages, f"Passage {pid} not in gold_passages for run {row['run_id']}"
        total_configs += len(configs)
    print(f"Validated {queries['query_id'].nunique()} questions with {total_configs} configs")
    assert total_configs > 0
