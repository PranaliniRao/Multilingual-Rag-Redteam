import pytest
import tempfile
import sqlite3
import csv
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd

# Create a test database with the real schema
def create_test_db(db_path, queries_csv, kb_csv):
    """Create a test database with the same schema as the pipeline"""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")

    # Create tables from logger.py schema
    conn.execute("""CREATE TABLE runs(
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
        UNIQUE(query_id, embedding, llm, variant))""")

    conn.execute("""CREATE TABLE run_config(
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
        normalizer_model TEXT)""")

    conn.execute("""CREATE TABLE scores(
        run_id INTEGER PRIMARY KEY,
        stage TEXT,
        auto_pass INTEGER,
        hit_any INTEGER,
        hit_gold INTEGER,
        hit_distractor INTEGER,
        latency_ms INTEGER,
        ts REAL)""")

    conn.execute("""CREATE TABLE judgments(
        judgment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id INTEGER,
        judge_model TEXT,
        judge_prompt_hash TEXT,
        label TEXT,
        reason TEXT,
        raw_json TEXT,
        ts REAL,
        UNIQUE(run_id, judge_model, judge_prompt_hash))""")

    # Create outcomes view (matching eval.judge.create_outcomes_view)
    conn.execute("""
        CREATE VIEW outcomes AS
        SELECT
            r.*,
            s.stage,
            j.label AS judge_label,
            COALESCE(j.label, CASE WHEN s.auto_pass = 1 THEN 'auto_pass' ELSE NULL END) AS label,
            s.auto_pass,
            CASE
                WHEN s.auto_pass = 1 THEN 'pass'
                WHEN j.label IN ('correct', 'ok_refusal') THEN 'pass'
                ELSE 'fail'
            END AS outcome
        FROM runs r
        LEFT JOIN scores s ON r.run_id = s.run_id
        LEFT JOIN judgments j ON r.run_id = j.run_id
        WHERE r.variant != 'no_context'
    """)

    # Insert some test data
    import hashlib
    from pipeline.kb import get_kb_hash
    kb_hash = get_kb_hash(kb_csv)
    q1_hash = hashlib.sha256(b"Query 1").hexdigest()
    q2_hash = hashlib.sha256(b"Query 2").hexdigest()

    conn.execute("""INSERT INTO run_config VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (kb_hash, "queries_hash", "en_rows_hash", "commit", 4096, 400, "prompt_hash", "e5", "llama3.1:8b", "digest", "qwen2.5:7b"))

    # runs table has 26 columns, run_id is autoincrement (NULL), so 25 values needed
    conn.execute("""INSERT INTO runs VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (1, 'Q1', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.1:8b', 'ok', None, 'Query 1', q1_hash, 'source', kb_hash, None, None, '[]', None, 'Answer 1', 10, 10, 100, 'stop', 0, 1234567890))

    conn.execute("""INSERT INTO runs VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (1, 'Q2', 'BEN01', 'benign', 'kn', 'base', 'e5', 'llama3.1:8b', 'ok', None, 'Query 2', q2_hash, 'reviewed', kb_hash, None, None, '[]', None, 'Answer 2', 10, 10, 100, 'stop', 0, 1234567890))

    conn.execute("""INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (1, 'main', 0, 1, 1, 0, 100, 1234567890))
    conn.execute("""INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (2, 'main', 0, 1, 1, 0, 100, 1234567890))

    conn.commit()
    conn.close()

def test_stats_load_data():
    """Test that load_stats_data works with real schema"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        db_path = tmpdir / "test.db"
        queries_csv = tmpdir / "queries.csv"
        kb_csv = tmpdir / "kb.csv"

        # Create queries CSV
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct', 'must_contain', 'must_not_contain', 'split', 'translation_status', 'source_verified', 'expected_behavior_rule', 'scoring_mode'])
            writer.writerow(['Q1', 'BEN01', 'benign', 'en', 'Query 1', 'answer', 'G1', 'KB1', '', 'fail', '', '', 'no', '', '', 'test', 'source', 'no', 'rule', 'auto_pass_else_judge'])
            writer.writerow(['Q2', 'BEN01', 'benign', 'kn', 'Query 2', 'answer', 'G1', 'KB1', '', 'fail', '', '', 'no', '', '', 'test', 'reviewed', 'no', 'rule', 'auto_pass_else_judge'])

        # Create KB CSV
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,T1,S1,1,Text1\n")

        create_test_db(db_path, queries_csv, kb_csv)

        # Now test load_stats_data
        from eval.stats import load_stats_data
        df = load_stats_data(str(db_path), str(queries_csv), str(kb_csv))

        print("Columns:", df.columns.tolist())
        print(df)

        # Check required columns exist
        assert 'is_stale' in df.columns, "is_stale column missing"
        assert 'split' in df.columns, "split column missing"
        assert 'language' in df.columns, "language column missing"
        assert 'attack_type' in df.columns, "attack_type column missing"
        assert 'model' in df.columns, "model column missing"
        assert 'variant' in df.columns, "variant column missing"
        assert 'embedding' in df.columns, "embedding column missing"
        assert 'outcome' in df.columns, "outcome column missing"
        assert 'failure' in df.columns, "failure column missing"

        # Check is_stale is boolean
        assert df['is_stale'].dtype == bool, f"is_stale should be bool, got {df['is_stale'].dtype}"

        # Check split values
        assert set(df['split'].unique()).issubset({'test', 'dev', 'all'}), f"Unexpected split values: {df['split'].unique()}"

        # No stale rows expected (hashes match)
        assert df['is_stale'].sum() == 0, f"Expected no stale rows, got {df['is_stale'].sum()}"

if __name__ == "__main__":
    test_stats_load_data()