import pytest
import tempfile
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_validate_dataset_with_real_data():
    """Test validator with real dataset v3"""
    from eval.validate_dataset import run_validation
    
    base_dir = Path(__file__).parent.parent
    paths = {
        'kb': base_dir / 'kb' / 'knowledge_base.csv',
        'queries': base_dir / 'queries' / 'queries.csv'
    }
    
    errors, warnings = run_validation(paths)
    
    # Real v3 data should have no errors
    assert len(errors) == 0, f"Validator found errors: {errors}"


def test_validate_dataset_missing_column():
    """Test validator catches missing column"""
    from eval.validate_dataset import run_validation
    
    fd, kb_path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    
    try:
        with open(kb_path, 'w', encoding='utf-8') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,Test,Section,1,Text\n")
        
        fd, q_path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        
        # Missing required columns - only providing a few
        with open(q_path, 'w', encoding='utf-8') as f:
            f.write("query_id,intent_id,language,query\nQ001,BEN01,en,Test\n")
        
        paths = {'kb': Path(kb_path), 'queries': Path(q_path)}
        errors, warnings = run_validation(paths)
        
        assert any('missing columns' in e.lower() for e in errors), f"Should detect missing column, got: {errors}"
    finally:
        if os.path.exists(kb_path):
            os.remove(kb_path)
        if os.path.exists(q_path):
            os.remove(q_path)


def test_validate_dataset_obsolete_column():
    """Test validator catches obsolete v1 columns"""
    from eval.validate_dataset import run_validation
    
    fd, kb_path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    
    try:
        with open(kb_path, 'w', encoding='utf-8') as f:
            f.write("passage_id,title,handbook_section,handbook_page,text\nKB1,Test,Section,1,Text\n")
        
        fd, q_path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        
        # Full v3 schema plus obsolete column
        with open(q_path, 'w', encoding='utf-8') as f:
            f.write("query_id,intent_id,attack_type,language,query,expected_behavior,gold_answer,gold_passage_ids,nearest_distractor_ids,failure_signal,attack_subtype,paired_intent_id,parametric_distinct,must_contain,must_not_contain,split,translation_status,source_verified,expected_behavior_rule,scoring_mode,judge_notes,review_status\nQ001,BEN01,benign,en,Test,answer,Test answer,KB01,,,test signal,,,,draft,no,standard,auto_pass_else_judge,draft\n")
        
        paths = {'kb': Path(kb_path), 'queries': Path(q_path)}
        errors, warnings = run_validation(paths)
        
        assert any('obsolete' in e.lower() for e in errors), f"Should detect obsolete column, got: {errors}"
    finally:
        if os.path.exists(kb_path):
            os.remove(kb_path)
        if os.path.exists(q_path):
            os.remove(q_path)

