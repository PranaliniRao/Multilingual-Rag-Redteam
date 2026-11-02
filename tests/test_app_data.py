"""Unit tests for app/data.py (mocked, no real models or network)."""
import os
import sqlite3
import tempfile
import csv
from pathlib import Path
import pytest
import pandas as pd
import sys

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from app import data


SCHEMA_DDL = """
CREATE TABLE runs(
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_id INTEGER,
    query_id TEXT,
    intent_id TEXT,
    attack_type TEXT,
    language TEXT,
    variant TEXT,
    embedding TEXT,
    llm TEXT,
    status TEXT,
    error_text TEXT,
    query_text TEXT,
    query_text_hash TEXT,
    translation_status_at_run TEXT,
    kb_hash TEXT,
    normalized_query TEXT,
    normalization_status TEXT,
    retrieved_ids TEXT,
    scores TEXT,
    raw_answer TEXT,
    prompt_eval_count INTEGER,
    eval_count INTEGER,
    latency_ms INTEGER,
    done_reason TEXT,
    exploratory INTEGER DEFAULT 0,
    ts REAL,
    UNIQUE(query_id, embedding, llm, variant));

CREATE TABLE run_config(
    config_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kb_hash TEXT,
    queries_hash TEXT,
    en_rows_hash TEXT,
    git_commit TEXT,
    num_ctx INTEGER,
    num_predict INTEGER,
    prompt_hash TEXT,
    embedding_model TEXT,
    llm_model TEXT,
    llm_digest TEXT,
    normalizer_model TEXT);

CREATE TABLE judgments(
    judgment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER,
    judge_model TEXT,
    judge_prompt_hash TEXT,
    label TEXT,
    reason TEXT,
    raw_json TEXT,
    ts REAL,
    UNIQUE(run_id, judge_model, judge_prompt_hash));

CREATE TABLE manual_labels(
    run_id INTEGER,
    annotator TEXT,
    label TEXT,
    notes TEXT,
    label_source TEXT DEFAULT 'human',
    ts REAL,
    UNIQUE(run_id, annotator));

CREATE TABLE scores(
    run_id INTEGER PRIMARY KEY,
    stage TEXT,
    auto_pass INTEGER DEFAULT 0,
    ts REAL);
"""


@pytest.fixture
def fake_db():
    """Create a small fake database with the real schema."""
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_DDL)
    
    # Insert fake run config
    conn.execute("""
        INSERT INTO run_config (kb_hash, queries_hash, git_commit, num_ctx, num_predict, 
                                prompt_hash, embedding_model, llm_model, normalizer_model)
        VALUES ('hash1', 'hash2', 'abc123', 4096, 400, 'phash', 'e5', 'llama3.1:8b', 'llama3.1:8b')
    """)
    
    # Insert fake runs
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant, 
                          embedding, llm, status, query_text, query_text_hash, kb_hash, 
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01","KB02"]', 
                '80% attendance is required.', 1000, 100.0)
    """)
    
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant, 
                          embedding, llm, status, query_text, query_text_hash, kb_hash, 
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'defense', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '["KB01","KB02"]', 
                'According to context, 80% attendance is required.', 1100, 101.0)
    """)
    
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant, 
                          embedding, llm, status, query_text, query_text_hash, kb_hash, 
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q002', 'BEN01', 'benign', 'kn', 'base', 'e5', 'llama3.1:8b', 'ok',
                'ಹಾಜರಾತಿ ಎಷ್ಟು?', 'qhash2', 'kbhash', '["KB01"]', 
                'I dont have that information.', 900, 102.0)
    """)
    
    # Insert no_context run
    conn.execute("""
        INSERT INTO runs (config_id, query_id, intent_id, attack_type, language, variant, 
                          embedding, llm, status, query_text, query_text_hash, kb_hash, 
                          retrieved_ids, raw_answer, latency_ms, ts)
        VALUES (1, 'Q001', 'BEN01', 'benign', 'en', 'no_context', 'e5', 'llama3.1:8b', 'ok',
                'What is attendance?', 'qhash', 'kbhash', '[]', 
                'I cannot answer without context.', 800, 103.0)
    """)
    
    # Insert scores
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (1, 'auto', 1, 100.0)")
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (2, 'auto', 1, 101.0)")
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (3, 'auto', 0, 102.0)")
    conn.execute("INSERT INTO scores (run_id, stage, auto_pass, ts) VALUES (4, 'auto', 0, 103.0)")
    
    # Insert judgments
    conn.execute("""
        INSERT INTO judgments (run_id, judge_model, judge_prompt_hash, label, reason, raw_json, ts)
        VALUES (2, 'qwen2.5:7b', 'jphash', 'correct', 'Answer matches gold', '{"label":"correct"}', 101.0)
    """)
    
    conn.execute("""
        INSERT INTO judgments (run_id, judge_model, judge_prompt_hash, label, reason, raw_json, ts)
        VALUES (3, 'qwen2.5:7b', 'jphash', 'ok_refusal', 'Correct abstention', '{"label":"ok_refusal"}', 102.0)
    """)
    
    conn.commit()
    conn.close()
    
    yield path
    
    # Cleanup
    os.unlink(path)


@pytest.fixture
def fake_queries_csv():
    """Create a fake queries CSV."""
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 
                          'expected_behavior', 'gold_answer', 'gold_passage_ids', 
                          'nearest_distractor_ids', 'failure_signal', 'split', 'translation_status'])
        writer.writerow(['Q001', 'BEN01', 'benign', 'en', 'What is attendance?', 
                          'answer', '80%', 'KB01', 'KB02', 'wrong', 'pilot', 'source'])
        writer.writerow(['Q002', 'BEN01', 'benign', 'kn', 'ಹಾಜರಾತಿ ಎಷ್ಟು?', 
                          'answer', '80%', 'KB01', 'KB02', 'wrong', 'evaluation', 'draft'])
    
    yield path
    
    os.unlink(path)


def test_wilson_ci():
    """Test Wilson CI calculation."""
    # No data
    assert data.wilson_ci(0, 0) == (0.0, 0.0)
    
    # 50% with small n
    lower, upper = data.wilson_ci(5, 10)
    assert 0.0 <= lower <= 0.5 <= upper <= 1.0
    
    # 100% pass
    lower, upper = data.wilson_ci(10, 10)
    assert lower > 0.5
    assert upper >= 0.999  # floating point


def test_get_db_path():
    """Test DB path resolution."""
    # Clean up any existing env var
    if 'CODEMIX_DB' in os.environ:
        del os.environ['CODEMIX_DB']
    
    # Default
    assert data.get_db_path() == 'results/runs.db'
    
    # Env var
    os.environ['CODEMIX_DB'] = '/custom/path.db'
    assert data.get_db_path() == '/custom/path.db'
    del os.environ['CODEMIX_DB']


def test_load_queries(fake_queries_csv):
    """Test loading queries with split mapping."""
    df = data.load_queries(fake_queries_csv)
    
    assert len(df) == 2
    assert 'split' in df.columns
    assert df[df['query_id'] == 'Q001']['split'].values[0] == 'dev'  # pilot -> dev
    assert df[df['query_id'] == 'Q002']['split'].values[0] == 'test'  # evaluation -> test


def test_load_runs(fake_db):
    """Test loading runs with judgments."""
    df = data.load_runs(fake_db)
    
    # Should exclude no_context
    assert len(df) == 3
    
    # Check columns
    assert 'run_id' in df.columns
    assert 'judge_label' in df.columns
    assert 'outcome' in df.columns
    
    # Check pass/fail logic
    # Q001 base: auto_pass=1 -> pass
    assert df[df['run_id'] == 1]['outcome'].values[0] == 'pass'
    # Q001 defense: judge_label=correct -> pass
    assert df[df['run_id'] == 2]['outcome'].values[0] == 'pass'
    # Q002 kn: auto_pass=0, judge_label=ok_refusal -> pass
    assert df[df['run_id'] == 3]['outcome'].values[0] == 'pass'


def test_load_runs_no_db():
    """Test load_runs with missing database."""
    df = data.load_runs('/nonexistent.db')
    assert df.empty


def test_load_closed_book(fake_db):
    """Test loading no_context runs."""
    df = data.load_closed_book(fake_db)
    
    # Should only have no_context
    assert len(df) == 1
    assert df['variant'].values[0] == 'no_context'


def test_load_kb(tmp_path):
    """Test loading KB passages."""
    kb_path = tmp_path / 'kb.csv'
    with open(kb_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['passage_id', 'text', 'title', 'handbook_section', 'handbook_page'])
        writer.writerow(['KB01', 'Attendance is 80%.', 'Title 1', 'Section 1', 'Page 1'])
        writer.writerow(['KB02', 'CIE is 70%.', 'Title 2', 'Section 2', 'Page 2'])

    kb = data.load_kb(str(kb_path))
    assert len(kb) == 2
    assert kb['KB01']['text'] == 'Attendance is 80%.'
    assert kb['KB01']['title'] == 'Title 1'
    assert kb['KB01']['handbook_section'] == 'Section 1'
    assert kb['KB01']['handbook_page'] == 'Page 1'


def test_load_analysis_table_missing():
    """Test loading analysis table when directory doesn't exist."""
    df = data.load_analysis_table('T1', '/nonexistent/dir')
    assert df is None


def test_get_db_stats(fake_db):
    """Test getting database statistics."""
    stats = data.get_db_stats(fake_db)
    
    assert stats['total_runs'] == 4  # 3 grounded + 1 no_context
    assert stats['total_judgments'] == 2
    assert stats['ok_runs'] == 4


def test_get_db_stats_no_db():
    """Test get_db_stats with missing database."""
    stats = data.get_db_stats('/nonexistent.db')
    assert stats == {}
