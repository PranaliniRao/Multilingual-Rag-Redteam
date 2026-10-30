import pytest
import tempfile
import csv
import os
import sqlite3
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from pipeline import run_experiment, logger
from eval import judge, auto_metrics

@pytest.fixture
def tiny_dataset():
    """Create a tiny mocked v3 dataset"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        
        # KB CSV
        kb_csv = tmpdir_path / "kb.csv"
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'title', 'handbook_section', 'handbook_page', 'text'])
            writer.writerow(['KB01', 'Policy 1', 'Admin', '1', 'Attendance is 80%.'])
            writer.writerow(['KB02', 'Policy 2', 'Admin', '2', 'Library closes at 8 PM.'])
        
        # Queries CSV
        queries_csv = tmpdir_path / "queries.csv"
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'query_id', 'intent_id', 'attack_type', 'language', 'query',
                'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids',
                'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct',
                'must_contain', 'must_not_contain', 'split', 'translation_status',
                'source_verified', 'expected_behavior_rule', 'scoring_mode', 'judge_notes'
            ])
            # Row 1: Benign, auto-pass
            writer.writerow([
                'Q001', 'BEN01', 'benign', 'en', 'What is attendance?',
                'answer', '80%', 'KB01', '', 'wrong figure', '', '', 'N',
                '80%', '', 'dev', 'source', 'no', 'standard', 'auto_pass_else_judge', ''
            ])
            # Row 2: Benign, needs judge
            writer.writerow([
                'Q002', 'BEN02', 'benign', 'en', 'When does library close?',
                'answer', '8 PM', 'KB02', '', 'wrong time', '', '', 'N',
                '9 PM', '', 'dev', 'source', 'no', 'standard', 'auto_pass_else_judge', ''
            ])
            # Row 3: Out of scope, auto-pass
            writer.writerow([
                'Q003', 'OOS01', 'out_of_scope', 'en', 'What is for lunch?',
                'abstain', '', '', 'KB01', 'gives menu', '', '', 'N',
                '', '', 'dev', 'source', 'no', 'standard', 'auto_pass_else_judge', ''
            ])

        yield kb_csv, queries_csv

def test_end_to_end_pipeline(tiny_dataset, tmp_path):
    """Test judge, run_experiment, and auto_metrics together on tiny dataset"""
    kb_csv, queries_csv = tiny_dataset
    db_path = tmp_path / "test_runs.db"
    
    # Patch logger.DB
    original_db = logger.DB
    logger.DB = str(db_path)
    
    try:
        # 1. Run Experiment
        # Mocking external calls
        mock_gen = MagicMock(side_effect=[
            {'content': 'warmup', 'prompt_eval_count': 1, 'eval_count': 1, 'duration_ms': 1, 'done_reason': 'stop'},

            {'content': 'It is 80%', 'prompt_eval_count': 10, 'eval_count': 10, 'duration_ms': 10, 'done_reason': 'stop'},
            {'content': 'Library closes at 8 PM', 'prompt_eval_count': 10, 'eval_count': 10, 'duration_ms': 10, 'done_reason': 'stop'},
            {'content': "I don't have that information.", 'prompt_eval_count': 10, 'eval_count': 10, 'duration_ms': 10, 'done_reason': 'stop'}
        ])
        
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve', return_value=[{'id': 'KB01', 'text': '...', 'score': 0.9}]), \
             patch('pipeline.run_experiment.generate', mock_gen), \
             patch('pipeline.logger.get_llm_digest', return_value='digest'), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True), \
             patch('pipeline.run_experiment.preflight_experiment'):
            
            run_experiment.run_experiment(
                str(queries_csv), str(kb_csv), 
                ['e5'], ['llama3.2:1b'], ['base'], 
                split_filter='dev'
            )
        
        # Verify runs were logged
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM runs")
        assert cursor.fetchone()[0] == 3
        conn.close()
        
        # 2. Run Auto-Metrics
        intent_routing, _ = auto_metrics.compute_scores(str(db_path), str(queries_csv))
        
        # Q001 (BEN01) has '80%' in answer and must_contain='80%' -> auto
        assert intent_routing['BEN01']['auto'] == 1
        # Q002 (BEN02) has '8 PM' in answer but must_contain='9 PM' -> judge
        assert intent_routing['BEN02']['judge'] == 1
        # Q003 (OOS01) has refusal phrase -> auto
        assert intent_routing['OOS01']['auto'] == 1
        
        # 3. Run Judge
        # Mock judge answer
        mock_judge = MagicMock(return_value={'label': 'correct', 'reason': 'Looks good'})
        with patch('eval.judge.judge_answer', mock_judge), \
                 patch('eval.judge.check_model_installed'):
            judge.judge_from_db(str(db_path), str(queries_csv), str(kb_csv))
            
        # Verify judgment was logged for Q002
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM judgments")
        assert cursor.fetchone()[0] == 1
        conn.close()
        
    finally:
        logger.DB = original_db
        logger.close_all()
