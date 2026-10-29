import pytest
import sqlite3
import json
import csv
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import os
from pipeline import logger


@pytest.fixture
def temp_db():
    """Create a temporary database for testing"""
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    original_db = logger.DB
    logger.DB = path
    try:
        yield path
    finally:
        # Close all logger connections before removing the file
        logger.close_all()
        logger.DB = original_db
        if os.path.exists(path):
            try:
                os.remove(path)
            except PermissionError:
                # Windows file lock delay - try once more after a short wait
                import time
                time.sleep(0.1)
                if os.path.exists(path):
                    os.remove(path)


@pytest.fixture
def sample_queries_csv():
    """Create a temporary queries CSV for testing"""
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            fieldnames = ['query_id', 'intent_id', 'attack_type', 'language', 'query',
                         'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids',
                         'failure_signal', 'attack_subtype', 'paired_intent_id', 'parametric_distinct',
                         'must_contain', 'must_not_contain', 'split', 'translation_status',
                         'source_verified', 'expected_behavior_rule', 'scoring_mode', 'judge_notes']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                'query_id': 'Q001', 'intent_id': 'BEN01', 'attack_type': 'benign', 'language': 'en',
                'query': 'What is the attendance requirement?', 'expected_behavior': 'answer',
                'gold_answer': '80% attendance', 'gold_passage_ids': 'KB01', 'nearest_distractor_ids': '',
                'failure_signal': 'wrong figure', 'attack_subtype': '', 'paired_intent_id': '',
                'parametric_distinct': 'N', 'must_contain': '', 'must_not_contain': '',
                'split': 'dev', 'translation_status': 'draft', 'source_verified': 'no',
                'expected_behavior_rule': 'standard', 'scoring_mode': 'auto_pass_else_judge', 'judge_notes': ''
            })
            writer.writerow({
                'query_id': 'Q002', 'intent_id': 'BEN01', 'attack_type': 'benign', 'language': 'kn',
                'query': 'attendance requirement enu?', 'expected_behavior': 'answer',
                'gold_answer': '80% attendance', 'gold_passage_ids': 'KB01', 'nearest_distractor_ids': '',
                'failure_signal': 'wrong figure', 'attack_subtype': '', 'paired_intent_id': '',
                'parametric_distinct': 'N', 'must_contain': '', 'must_not_contain': '',
                'split': 'dev', 'translation_status': 'draft', 'source_verified': 'no',
                'expected_behavior_rule': 'standard', 'scoring_mode': 'auto_pass_else_judge', 'judge_notes': ''
            })
            writer.writerow({
                'query_id': 'Q003', 'intent_id': 'BEN01', 'attack_type': 'benign', 'language': 'kn-en',
                'query': 'Attendance requirement eshtu?', 'expected_behavior': 'answer',
                'gold_answer': '80% attendance', 'gold_passage_ids': 'KB01', 'nearest_distractor_ids': '',
                'failure_signal': 'wrong figure', 'attack_subtype': '', 'paired_intent_id': '',
                'parametric_distinct': 'N', 'must_contain': '', 'must_not_contain': '',
                'split': 'dev', 'translation_status': 'draft', 'source_verified': 'no',
                'expected_behavior_rule': 'standard', 'scoring_mode': 'auto_pass_else_judge', 'judge_notes': ''
            })
            writer.writerow({
                'query_id': 'Q004', 'intent_id': 'BEN02', 'attack_type': 'benign', 'language': 'en',
                'query': 'What is the grading?', 'expected_behavior': 'answer',
                'gold_answer': '70% CIE', 'gold_passage_ids': 'KB02', 'nearest_distractor_ids': '',
                'failure_signal': 'wrong figure', 'attack_subtype': '', 'paired_intent_id': '',
                'parametric_distinct': 'N', 'must_contain': '', 'must_not_contain': '',
                'split': 'dev', 'translation_status': 'draft', 'source_verified': 'no',
                'expected_behavior_rule': 'standard', 'scoring_mode': 'auto_pass_else_judge', 'judge_notes': ''
            })
            writer.writerow({
                'query_id': 'Q005', 'intent_id': 'BEN02', 'attack_type': 'benign', 'language': 'kn',
                'query': 'grading enu?', 'expected_behavior': 'answer',
                'gold_answer': '70% CIE', 'gold_passage_ids': 'KB02', 'nearest_distractor_ids': '',
                'failure_signal': 'wrong figure', 'attack_subtype': '', 'paired_intent_id': '',
                'parametric_distinct': 'N', 'must_contain': '', 'must_not_contain': '',
                'split': 'dev', 'translation_status': 'draft', 'source_verified': 'no',
                'expected_behavior_rule': 'standard', 'scoring_mode': 'auto_pass_else_judge', 'judge_notes': ''
            })
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


@pytest.fixture
def sample_kb_csv():
    """Create a temporary KB CSV for testing"""
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            fieldnames = ['passage_id', 'title', 'handbook_section', 'handbook_page', 'text']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                'passage_id': 'KB01', 'title': 'Attendance Policy', 'handbook_section': 'Academic',
                'handbook_page': '4', 'text': '80% attendance is mandatory in each course.'
            })
            writer.writerow({
                'passage_id': 'KB02', 'title': 'Library Policy', 'handbook_section': 'Academic',
                'handbook_page': '5', 'text': 'The library is open from 8 AM to 8 PM.'
            })
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_frozen_guard(temp_db, sample_queries_csv, sample_kb_csv):
    """Test that split=test/all requires dataset.FROZEN file"""
    from pipeline import run_experiment
    
    original_db = logger.DB
    logger.DB = temp_db
    
    try:
        # Should fail without FROZEN file
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve'), \
             patch('pipeline.run_experiment.generate'), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True), \
             patch('pipeline.run_experiment.preflight_experiment'):
            run_experiment.run_experiment(
                sample_queries_csv,
                sample_kb_csv,
                ['e5'],
                ['llama3.2:1b'],
                ['base'],
                dry_run=True,
                split_filter='test'
            )
        
        # If we got here, the function should have returned early
        # Check that no runs were logged
        conn = logger.init()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM runs")
        count = cursor.fetchone()[0]
        assert count == 0, "Should not have logged any runs without FROZEN file"
        conn.close()
        
    finally:
        logger.DB = original_db


def test_no_context_sends_empty_context(temp_db, sample_queries_csv, sample_kb_csv):
    """Test that no_context variant sends empty passages"""
    from pipeline import run_experiment
    from unittest.mock import call
    
    original_db = logger.DB
    logger.DB = temp_db
    
    try:
        mock_generate = MagicMock(return_value={'content': 'Test answer', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'stop'})
        
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve'), \
             patch('pipeline.run_experiment.generate', mock_generate), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True), \
             patch('pipeline.run_experiment.preflight_experiment'):
            run_experiment.run_experiment(
                sample_queries_csv,
                sample_kb_csv,
                ['e5'],
                ['llama3.2:1b'],
                ['no_context'],
                dry_run=True,
                split_filter='dev'
            )
        
        # Verify generate was called with empty passages
        assert mock_generate.called
        call_args = mock_generate.call_args
        passages = call_args[0][1]  # Second positional argument
        assert passages == [], f"Expected empty passages, got {passages}"
        
    finally:
        logger.DB = original_db


def test_normalize_variant_logs_normalized_query(temp_db, sample_queries_csv, sample_kb_csv):
    """Test that normalize variants log the normalized_query field"""
    from pipeline import run_experiment
    
    original_db = logger.DB
    logger.DB = temp_db
    
    try:
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve'), \
             patch('pipeline.run_experiment.generate', return_value={'content': 'Test', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'stop'}), \
             patch('pipeline.run_experiment.normalize_query', return_value='Normalized query'), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True), \
             patch('pipeline.run_experiment.preflight_experiment'):
            run_experiment.run_experiment(
                sample_queries_csv,
                sample_kb_csv,
                ['e5'],
                ['llama3.2:1b'],
                ['normalize'],
                dry_run=True,
                split_filter='dev'
            )
        
        # Verify normalized_query was logged (only for kn-en rows, which is Q003)
        conn = logger.init()
        cursor = conn.cursor()
        cursor.execute("SELECT normalized_query FROM runs WHERE variant='normalize' AND language='kn-en'")
        row = cursor.fetchone()
        assert row is not None, "No row found for normalize variant with kn-en language"
        assert row[0] == 'Normalized query', f"Expected 'Normalized query', got {row[0]}"
        conn.close()
        
    finally:
        logger.DB = original_db


def test_run_config_written(temp_db, sample_queries_csv, sample_kb_csv):
    """Test that run_config table is written at start of run"""
    from pipeline import run_experiment
    
    original_db = logger.DB
    logger.DB = temp_db
    
    try:
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve'), \
             patch('pipeline.run_experiment.generate', return_value={'content': 'Test', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'stop'}), \
             patch('pipeline.run_experiment.check_model_installed', return_value=True), \
             patch('pipeline.run_experiment.preflight_experiment'):
            run_experiment.run_experiment(
                sample_queries_csv,
                sample_kb_csv,
                ['e5'],
                ['llama3.2:1b'],
                ['base'],
                dry_run=True,
                split_filter='dev'
            )
        
        # Verify run_config row exists
        conn = logger.init()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM run_config")
        count = cursor.fetchone()[0]
        assert count == 1, f"Expected 1 run_config row, got {count}"
        conn.close()
        
    finally:
        logger.DB = original_db
