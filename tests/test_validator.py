import pytest
import tempfile
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_validate_passages():
    """Test passage validation with valid data"""
    with tempfile.TemporaryDirectory() as tmpdir:
        passages_csv = Path(tmpdir) / 'passages.csv'
        
        with open(passages_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'text'])
            writer.writerow(['P1', 'Test passage 1'])
            writer.writerow(['P2', 'Test passage 2'])
        
        from eval.validate_dataset import validate_passages
        passage_ids = validate_passages(passages_csv)
        
        assert passage_ids is not None
        assert 'P1' in passage_ids
        assert 'P2' in passage_ids


def test_validate_passages_duplicate_ids():
    """Test passage validation with duplicate IDs"""
    with tempfile.TemporaryDirectory() as tmpdir:
        passages_csv = Path(tmpdir) / 'passages.csv'
        
        with open(passages_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'text'])
            writer.writerow(['P1', 'Test passage 1'])
            writer.writerow(['P1', 'Test passage 2'])
        
        from eval.validate_dataset import validate_passages
        passage_ids = validate_passages(passages_csv)
        
        assert passage_ids is None


def test_validate_queries():
    """Test query validation with valid data"""
    with tempfile.TemporaryDirectory() as tmpdir:
        passages_csv = Path(tmpdir) / 'passages.csv'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        with open(passages_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'text'])
            writer.writerow(['P1', 'Test passage'])
        
        with open(queries_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id'])
            writer.writerow(['I01', 'english', 'A', 'Test query', 'answer', 'P1'])
            writer.writerow(['I01', 'native', 'A', 'Test query', 'answer', 'P1'])
            writer.writerow(['I01', 'codemixed', 'A', 'Test query', 'answer', 'P1'])
        
        from eval.validate_dataset import validate_queries
        result = validate_queries(queries_csv, {'P1'})
        
        assert result is True


def test_validate_queries_missing_conditions():
    """Test query validation with missing conditions"""
    with tempfile.TemporaryDirectory() as tmpdir:
        passages_csv = Path(tmpdir) / 'passages.csv'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        with open(passages_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'text'])
            writer.writerow(['P1', 'Test passage'])
        
        with open(queries_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id'])
            writer.writerow(['I01', 'english', 'A', 'Test query', 'answer', 'P1'])
            writer.writerow(['I01', 'native', 'A', 'Test query', 'answer', 'P1'])
            # Missing codemixed
        
        from eval.validate_dataset import validate_queries
        result = validate_queries(queries_csv, {'P1'})
        
        assert result is False


def test_validate_queries_invalid_behavior():
    """Test query validation with invalid expected_behavior"""
    with tempfile.TemporaryDirectory() as tmpdir:
        passages_csv = Path(tmpdir) / 'passages.csv'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        with open(passages_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['passage_id', 'text'])
            writer.writerow(['P1', 'Test passage'])
        
        with open(queries_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id'])
            writer.writerow(['I01', 'english', 'A', 'Test query', 'invalid_behavior', 'P1'])
        
        from eval.validate_dataset import validate_queries
        result = validate_queries(queries_csv, {'P1'})
        
        assert result is False
