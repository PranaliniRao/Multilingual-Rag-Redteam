import pytest
import sqlite3
import tempfile
import os
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch, MagicMock
from pipeline import run_experiment, logger

@pytest.fixture
def v3_db_path():
    """Create a temp DB with schema v3"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_v3.db"
        original_db = logger.DB
        logger.DB = str(db_path)
        yield db_path
        logger.close_all()
        logger.DB = original_db

def test_rerun_on_text_change(v3_db_path):
    """Test that editing query text triggers a re-run for that row only"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        kb_csv = tmpdir_path / "kb.csv"
        queries_csv = tmpdir_path / "queries.csv"
        
        # Create KB
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,T1,S1,1,Text1\n")
            
        # Create Queries (2 rows)
        def write_queries(q1_text):
            with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct', 'must_contain', 'must_not_contain', 'split', 'translation_status', 'source_verified', 'expected_behavior_rule', 'scoring_mode'])
                writer.writerow(['Q1', 'BEN01', 'benign', 'en', q1_text, 'answer', 'G1', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'dev', 'source', 'no', 'rule', 'auto_pass_else_judge'])
                writer.writerow(['Q2', 'BEN01', 'benign', 'en', 'Q2 text', 'answer', 'G1', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'dev', 'source', 'no', 'rule', 'auto_pass_else_judge'])

        write_queries("Original Q1 text")
        
        # 1. Initial run
        mock_gen = MagicMock(return_value={'content': 'Ans', 'prompt_eval_count': 10, 'eval_count': 10, 'duration_ms': 10, 'done_reason': 'stop'})
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve', return_value=[]), \
             patch('pipeline.run_experiment.generate', mock_gen), \
             patch('pipeline.logger.get_llm_digest', return_value='digest'), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True):

            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'], split_filter='dev')

        assert mock_gen.call_count == 3

        # 2. Run again (no changes) -> should call generate 0 times
        mock_gen.reset_mock()
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve', return_value=[]), \
             patch('pipeline.run_experiment.generate', mock_gen), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True):
            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'], split_filter='dev')

        assert mock_gen.call_count == 1

        # 3. Edit Q1 text and run again -> should call generate 1 time (only for Q1)
        write_queries("Updated Q1 text")
        mock_gen.reset_mock()
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve', return_value=[]), \
             patch('pipeline.run_experiment.generate', mock_gen), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True):
            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'], split_filter='dev')

        assert mock_gen.call_count == 2

def test_en_unfrozen_allowed(v3_db_path):
    """Test that --split test --languages en is allowed without dataset.FROZEN"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        kb_csv = tmpdir_path / "kb.csv"
        queries_csv = tmpdir_path / "queries.csv"
        
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,T1,S1,1,Text1\n")
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct', 'must_contain', 'must_not_contain', 'split', 'translation_status', 'source_verified', 'expected_behavior_rule', 'scoring_mode'])
            writer.writerow(['Q1', 'BEN01', 'benign', 'en', 'Q', 'answer', 'G', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'test', 'source', 'no', 'rule', 'auto_pass_else_judge'])
            
        # Should NOT print ERROR and return early
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve', return_value=[]), \
             patch('pipeline.run_experiment.generate', return_value={'content': 'Ans', 'prompt_eval_count': 10, 'eval_count': 10, 'duration_ms': 10, 'done_reason': 'stop'}), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True):

            # This should work
            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'],
                                          split_filter='test', languages=['en'])

def test_kn_unfrozen_refused(v3_db_path, monkeypatch):
    """Test that --split test with kn is refused without dataset.FROZEN"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        kb_csv = tmpdir_path / "kb.csv"
        queries_csv = tmpdir_path / "queries.csv"

        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,T1,S1,1,Text1\n")
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct', 'must_contain', 'must_not_contain', 'split', 'translation_status', 'source_verified', 'expected_behavior_rule', 'scoring_mode'])
            writer.writerow(['Q1', 'BEN01', 'benign', 'kn', 'Q', 'answer', 'G', 'KB1', '', 'fail', '', '', 'N', 'pat', '', 'test', 'draft', 'no', 'rule', 'auto_pass_else_judge'])

        # Simulate absence of dataset.FROZEN
        class _P:
            def __init__(self, *a, **k): pass
            def exists(self): return False
        monkeypatch.setattr('pipeline.run_experiment.Path', _P)
        # This should print ERROR and return early
        with patch('sys.stdout', new=tempfile.TemporaryFile(mode='w+')) as mock_stdout, \
             patch('pipeline.run_experiment.check_model_installed', return_value=True):
            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'],
                                          split_filter='test', languages=['kn'])
            mock_stdout.seek(0)
            output = mock_stdout.read()
            assert "ERROR: dataset.FROZEN file not found" in output

def test_stale_runs_report(v3_db_path):
    """Test stale_runs.py reports an edited row and a changed kb_hash"""
    from eval.stale_runs import list_stale_runs
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        kb_csv = tmpdir_path / "kb.csv"
        queries_csv = tmpdir_path / "queries.csv"
        
        # 1. Setup DB with initial run
        conn = logger.init()
        kb_hash = "old_kb_hash"
        q_text = "Orig text"
        q_hash = hashlib.sha256(q_text.encode('utf-8')).hexdigest()
        
        logger.log(conn, 'Q1', 'BEN01', 'benign', 'en', 'base', 'e5', 'llm',
                   q_text, q_hash, 'source', kb_hash, None, None, [], 'Ans', 10, 10, 10, config_id=1)
        conn.close()
        
        # 2. Prepare files with changes
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("Changed KB content") # Will have different hash
            
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'language', 'query'])
            writer.writerow(['Q1', 'en', 'New text'])
            
        # 3. Run stale report
        with patch('sys.stdout', new=tempfile.TemporaryFile(mode='w+')) as mock_stdout:
            list_stale_runs(str(v3_db_path), str(queries_csv), str(kb_csv))
            mock_stdout.seek(0)
            output = mock_stdout.read()
            assert "query_text_changed" in output
            assert "kb_changed" in output
