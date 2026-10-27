import pytest
import json
import sqlite3
import csv
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
from eval.judge import judge_answer, create_outcomes_view, judge_from_db
from pipeline import run_experiment, logger
from eval.merge_review import merge_review

def test_judge_parser_robustness():
    """Test that judge_answer extracts JSON even with extra text"""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": "Here is the result: {\"label\": \"correct\", \"reason\": \"All good\"} and some footer."}
    }
    mock_response.raise_for_status = MagicMock()
    
    with patch('requests.post', return_value=mock_response):
        result = judge_answer("q", "beh", "rule", "gold", "fail", "notes", [], "ans",
                             judge_model="qwen2.5:3b", model_under_test="llama3.2:1b")
        assert result['label'] == 'correct'
        assert result['reason'] == 'All good'

def test_outcomes_view():
    """Test the outcomes view logic"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Setup tables
        cursor.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY, query_id TEXT, variant TEXT, embedding TEXT, llm TEXT)")
        cursor.execute("CREATE TABLE scores (run_id INTEGER PRIMARY KEY, stage TEXT, auto_pass INTEGER)")
        cursor.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
        
        # Row 1: auto-pass
        cursor.execute("INSERT INTO runs VALUES (1, 'Q1', 'base', 'e5', 'llm')")
        cursor.execute("INSERT INTO scores VALUES (1, 'auto', 1)")
        
        # Row 2: judge-pass
        cursor.execute("INSERT INTO runs VALUES (2, 'Q2', 'base', 'e5', 'llm')")
        cursor.execute("INSERT INTO scores VALUES (2, 'judge', 0)")
        cursor.execute("INSERT INTO judgments VALUES (2, 'correct')")
        
        # Row 3: fail
        cursor.execute("INSERT INTO runs VALUES (3, 'Q3', 'base', 'e5', 'llm')")
        cursor.execute("INSERT INTO scores VALUES (3, 'judge', 0)")
        cursor.execute("INSERT INTO judgments VALUES (3, 'wrong_fact')")
        
        conn.commit()
        conn.close()
        
        create_outcomes_view(db_path)
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT query_id, outcome FROM outcomes ORDER BY query_id")
        rows = cursor.fetchall()
        assert rows == [('Q1', 'pass'), ('Q2', 'pass'), ('Q3', 'fail')]
        conn.close()

def test_run_experiment_language_filter():
    """Test --languages filter in run_experiment"""
    from pipeline.run_experiment import load_queries
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8-sig') as tmp:
        writer = csv.DictWriter(tmp, fieldnames=['query_id', 'language', 'split', 'translation_status'])
        writer.writeheader()
        writer.writerow({'query_id': 'Q1', 'language': 'en', 'split': 'dev', 'translation_status': 'source'})
        writer.writerow({'query_id': 'Q2', 'language': 'kn', 'split': 'dev', 'translation_status': 'draft'})
        tmp_path = tmp.name

    try:
        # Filter for 'en' only
        queries = load_queries(tmp_path, split_filter='dev', languages=['en'])
        assert len(queries) == 1
        assert queries[0]['query_id'] == 'Q1'
        
        # Filter for 'kn' only
        queries = load_queries(tmp_path, split_filter='dev', languages=['kn'])
        assert len(queries) == 1
        assert queries[0]['query_id'] == 'Q2'
    finally:
        os.remove(tmp_path)

def test_only_reviewed_filter():
    """Test --only-reviewed filter in run_experiment"""
    from pipeline.run_experiment import load_queries
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8-sig') as tmp:
        writer = csv.DictWriter(tmp, fieldnames=['query_id', 'language', 'split', 'translation_status'])
        writer.writeheader()
        writer.writerow({'query_id': 'Q1', 'language': 'en', 'split': 'dev', 'translation_status': 'source'})
        writer.writerow({'query_id': 'Q2', 'language': 'kn', 'split': 'dev', 'translation_status': 'reviewed'})
        writer.writerow({'query_id': 'Q3', 'language': 'kn', 'split': 'dev', 'translation_status': 'draft'})
        tmp_path = tmp.name

    try:
        # only_reviewed=True should skip Q3
        queries = load_queries(tmp_path, split_filter='dev', only_reviewed=True)
        assert len(queries) == 2
        ids = [q['query_id'] for q in queries]
        assert 'Q1' in ids
        assert 'Q2' in ids
        assert 'Q3' not in ids
    finally:
        os.remove(tmp_path)

def test_merge_review_logic():
    """Test merge_review.py logic with a fixture sheet"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        queries_csv = tmpdir_path / "queries.csv"
        review_sheet = tmpdir_path / "review.csv"
        output_csv = tmpdir_path / "queries_reviewed.csv"
        
        # 1. Create queries.csv
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'language', 'query', 'translation_status', 'split', 'attack_type', 'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct', 'must_contain', 'must_not_contain', 'expected_behavior_rule', 'scoring_mode'])
            writer.writerow(['Q1', 'BEN01', 'en', 'Orig EN', 'source', 'dev', 'benign', 'answer', 'Gold', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'rule', 'auto_pass_else_judge'])
            writer.writerow(['Q2', 'BEN01', 'kn', 'Orig KN', 'draft', 'dev', 'benign', 'answer', 'Gold', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'rule', 'auto_pass_else_judge'])
        
        # 2. Create review sheet
        with open(review_sheet, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'kn_draft', 'kn_final', 'kn_same_meaning', 'kn_natural_1_5', 'kn_reviewer'])
            # BEN01: kn updated and reviewed
            writer.writerow(['BEN01', 'Orig KN', 'Final KN', 'y', '5', 'ReviewerA'])
            
        merge_review(str(review_sheet), str(queries_csv), str(output_csv))
        
        # 3. Verify output
        with open(output_csv, 'r', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
            kn_row = next(r for r in rows if r['language'] == 'kn')
            assert kn_row['query'] == 'Final KN'
            assert kn_row['translation_status'] == 'reviewed'
