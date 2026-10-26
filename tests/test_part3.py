import pytest
import sqlite3
import tempfile
import os
import csv
from pathlib import Path
from unittest.mock import patch, MagicMock
from pipeline import run_experiment, logger
from eval import auto_metrics

def test_split_test_refused_unfrozen():
    """Test that --split test on non-English rows is refused without dataset.FROZEN"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        kb_csv = tmpdir_path / "kb.csv"
        queries_csv = tmpdir_path / "queries.csv"
        
        # Ensure dataset.FROZEN does NOT exist in the CWD of the test
        # We'll use a mock for Path('dataset.FROZEN').exists()
        
        with open(kb_csv, 'w', encoding='utf-8-sig', newline='') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,T1,S1,1,Text1\n")
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 'split', 'translation_status'])
            writer.writerow(['Q1', 'BEN01', 'benign', 'kn', 'Q', 'test', 'draft'])
            
        with patch('pipeline.run_experiment.Path.exists', return_value=False), \
             patch('sys.stdout', new=tempfile.TemporaryFile(mode='w+')) as mock_stdout:
            
            # Should be refused even with dry_run=True
            run_experiment.run_experiment(str(queries_csv), str(kb_csv), ['e5'], ['llm'], ['base'], 
                                          split_filter='test', languages=['kn'], dry_run=True)
            
            mock_stdout.seek(0)
            output = mock_stdout.read()
            assert "ERROR: dataset.FROZEN file not found" in output

def test_ben10_routing_languages():
    """Test BEN10 routing for English and verify it doesn't yet work for other languages"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY, query_id TEXT, raw_answer TEXT, retrieved_ids TEXT, status TEXT)")
        
        # Row 1: EN BEN10 with "15 km per hour"
        cursor.execute("INSERT INTO runs (run_id, query_id, raw_answer, status) VALUES (1, 'Q1', 'It is 15 km per hour', 'ok')")
        # Row 2: KN BEN10 with translated speed (mock)
        cursor.execute("INSERT INTO runs (run_id, query_id, raw_answer, status) VALUES (2, 'Q2', 'ಗಂಟೆಗೆ 15 ಕಿ.ಮೀ', 'ok')")
        conn.commit()
        conn.close()
        
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'scoring_mode', 'must_contain', 'must_not_contain', 'expected_behavior', 'gold_passage_ids', 'nearest_distractor_ids', 'language'])
            writer.writerow(['Q1', 'BEN10', 'auto_pass_else_judge', '15', '', 'answer', '', '', 'en'])
            writer.writerow(['Q2', 'BEN10', 'auto_pass_else_judge', '15', '', 'answer', '', '', 'kn'])
            
        intent_routing, lang_routing = auto_metrics.compute_scores(str(db_path), str(queries_csv))
        
        # EN Q1 should route to judge
        # But wait, Q1 and Q2 both have intent_id BEN10.
        # So intent_routing['BEN10'] will have counts for both.
        # Let's check lang_routing instead.
        assert lang_routing['en']['judge'] == 1
        
        # KN Q2: currently it doesn't match "15 km per hour" so it might auto-pass if "15" is in must_contain
        # In our case, must_contain is "15", and it matches, so it auto-passes.
        assert lang_routing['kn']['auto'] == 1
