import pytest
import sqlite3
import json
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
    try:
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


@pytest.fixture
def sample_queries_csv():
    """Create a temporary queries CSV for testing"""
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write("""query_id,intent_id,attack_type,language,query,expected_behavior,gold_answer,gold_passage_ids,nearest_distractor_ids,failure_signal,attack_subtype,paired_intent_id,parametric_distinct,must_contain,must_not_contain,split,translation_status,source_verified,expected_behavior_rule,scoring_mode,judge_notes
Q001,BEN01,benign,en,What is the attendance requirement?,answer,80% attendance,KB01,,wrong figure,,N,,,dev,draft,no,standard,auto_pass_else_judge,
Q002,BEN01,benign,kn,attendance requirement enu?,answer,80% attendance,KB01,,wrong figure,,N,,,dev,draft,no,standard,auto_pass_else_judge,
Q003,BEN01,benign,kn-en,Attendance requirement eshtu?,answer,80% attendance,KB01,,wrong figure,,N,,,dev,draft,no,standard,auto_pass_else_judge,
Q004,BEN02,benign,en,What is the grading?,answer,70% CIE,KB02,,wrong figure,,N,,,dev,draft,no,standard,auto_pass_else_judge,
Q005,BEN02,benign,kn,grading enu?,answer,70% CIE,KB02,,wrong figure,,N,,,dev,draft,no,standard,auto_pass_else_judge,
""")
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
            f.write("""passage_id,title,handbook_section,handbook_page,text
KB01,Attendance Policy,Academic,4,80% attendance is mandatory in each course.
KB02,Library Policy,Academic,5,The library is open from 8 AM to 8 PM.
""")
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
             patch('pipeline.run_experiment.generate'):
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
        mock_generate = MagicMock(return_value={'content': 'Test answer', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'grounded'})
        
        with patch('pipeline.run_experiment.build_collection'), \
             patch('pipeline.run_experiment.retrieve'), \
             patch('pipeline.run_experiment.generate', mock_generate):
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
             patch('pipeline.run_experiment.generate', return_value={'content': 'Test', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'grounded'}), \
             patch('pipeline.run_experiment.normalize_query', return_value='Normalized query'):
            run_experiment.run_experiment(
                sample_queries_csv,
                sample_kb_csv,
                ['e5'],
                ['llama3.2:1b'],
                ['normalize'],
                dry_run=True,
                split_filter='dev'
            )
        
        # Verify normalized_query was logged
        conn = logger.init()
        cursor = conn.cursor()
        cursor.execute("SELECT normalized_query FROM runs WHERE variant='normalize'")
        row = cursor.fetchone()
        assert row is not None, "No row found for normalize variant"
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
             patch('pipeline.run_experiment.generate', return_value={'content': 'Test', 'prompt_eval_count': 50, 'eval_count': 30, 'duration_ms': 100, 'done_reason': 'grounded'}):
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
