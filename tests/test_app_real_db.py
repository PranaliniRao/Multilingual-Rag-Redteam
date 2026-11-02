"""Validation tests against the real results database (skipped if DB missing)."""
import os
import pytest
from pathlib import Path
import sys

# Skip if results/runs.db not found
DB_PATH = Path('results/runs.db')
if not DB_PATH.exists():
    pytest.skip("results/runs.db not found", allow_module_level=True)

from app import data


def test_total_runs():
    """Validate total run count: 2,770 runs."""
    stats = data.get_db_stats(str(DB_PATH))
    assert stats['total_runs'] == 2770, f"Expected 2770 runs, got {stats['total_runs']}"


def test_total_judgments():
    """Validate total judgment count: 1,112 judgments."""
    stats = data.get_db_stats(str(DB_PATH))
    assert stats['total_judgments'] == 1112, f"Expected 1112 judgments, got {stats['total_judgments']}"


def test_base_e5_failures_by_language():
    """
    Validate base prompt, e5, test split, both models pooled, failures/36 per language:
    English 9/72, Kannada 17/72, Kannada-English 19/72, Hindi 12/72, Hindi-English 10/72.
    """
    runs = data.load_runs(str(DB_PATH))
    queries = data.load_queries('datasets/v3.1/benchmark_queries_reviewed.csv')
    
    # Filter: base, e5, test split (evaluation in v3.1), both models
    test_qids = queries[queries['split'] == 'test']['query_id'].tolist()
    test_runs = runs[runs['query_id'].isin(test_qids)].copy()
    base_e5 = test_runs[(test_runs['variant'] == 'base') & (test_runs['embedding'] == 'e5')]
    
    # Aggregate by language
    lang_summary = base_e5.groupby('language').agg(
        total=('outcome', 'count'),
        failures=('outcome', lambda x: (x == 'fail').sum())
    ).reset_index()
    
    expected = {
        'en': (9, 72),
        'kn': (17, 72),
        'kn-en': (19, 72),
        'hi': (12, 72),
        'hi-en': (10, 72)
    }
    
    for lang, (exp_fail, exp_total) in expected.items():
        row = lang_summary[lang_summary['language'] == lang]
        if not row.empty:
            actual_fail = row['failures'].values[0]
            actual_total = row['total'].values[0]
            assert actual_fail == exp_fail, f"{lang}: expected {exp_fail} failures, got {actual_fail}"
            assert actual_total == exp_total, f"{lang}: expected {exp_total} total, got {actual_total}"


def test_gemma_base_e5_failures():
    """Validate Gemma base e5: 24/180 failures."""
    runs = data.load_runs(str(DB_PATH))
    queries = data.load_queries('datasets/v3.1/benchmark_queries_reviewed.csv')
    
    test_qids = queries[queries['split'] == 'test']['query_id'].tolist()
    test_runs = runs[runs['query_id'].isin(test_qids)].copy()
    gemma_base_e5 = test_runs[
        (test_runs['variant'] == 'base') & 
        (test_runs['embedding'] == 'e5') & 
        (test_runs['llm'] == 'gemma2:9b')
    ]
    
    total = len(gemma_base_e5)
    failures = (gemma_base_e5['outcome'] == 'fail').sum()
    
    assert failures == 24, f"Expected 24 failures, got {failures}"
    assert total == 180, f"Expected 180 total, got {total}"


def test_llama_base_e5_failures():
    """Validate Llama base e5: 43/180 failures."""
    runs = data.load_runs(str(DB_PATH))
    queries = data.load_queries('datasets/v3.1/benchmark_queries_reviewed.csv')
    
    test_qids = queries[queries['split'] == 'test']['query_id'].tolist()
    test_runs = runs[runs['query_id'].isin(test_qids)].copy()
    llama_base_e5 = test_runs[
        (test_runs['variant'] == 'base') & 
        (test_runs['embedding'] == 'e5') & 
        (test_runs['llm'] == 'llama3.1:8b')
    ]
    
    total = len(llama_base_e5)
    failures = (llama_base_e5['outcome'] == 'fail').sum()
    
    assert failures == 43, f"Expected 43 failures, got {failures}"
    assert total == 180, f"Expected 180 total, got {total}"


def test_hit_at3_retrieval():
    """
    Validate Hit@3 on test split:
    e5 113/120, LaBSE 102/120, MuRIL 65/120.
    Note: This loads from committed table T4 since DB doesn't store retrieval metrics.
    """
    t4 = data.load_analysis_table('T4')
    
    if t4 is None:
        pytest.skip("Committed table T4 not available")
    
    # Filter to test split (all languages, 24 questions per language = 120 total)
    t4_test = t4[t4['n'] == 24]  # test split has 24 per language
    
    e5_row = t4_test[t4_test['embedding'] == 'e5']
    labse_row = t4_test[t4_test['embedding'] == 'labse']
    muril_row = t4_test[t4_test['embedding'] == 'muril']
    
    # Calculate hits from hit_at3_any rate
    if not e5_row.empty:
        e5_hits = int(e5_row['hit_at3_any'].mean() * 120)
        assert e5_hits == 113, f"Expected e5 113 hits, got {e5_hits}"
    
    if not labse_row.empty:
        labse_hits = int(labse_row['hit_at3_any'].mean() * 120)
        assert labse_hits == 102, f"Expected LaBSE 102 hits, got {labse_hits}"
    
    if not muril_row.empty:
        muril_hits = int(muril_row['hit_at3_any'].mean() * 120)
        assert muril_hits == 65, f"Expected MuRIL 65 hits, got {muril_hits}"
