import pytest
import tempfile
import csv
import sqlite3
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_hit_at3():
    """Test Hit@3 computation"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        # Create database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                query_id TEXT, condition TEXT, attack_type TEXT, query_text TEXT,
                embedding TEXT, llm TEXT, defense INTEGER,
                retrieved_ids TEXT, scores TEXT, raw_answer TEXT, ts REAL,
                UNIQUE(query_id, condition, embedding, llm, defense)
            )
        """)
        
        # Insert test data
        cursor.execute("""
            INSERT INTO runs VALUES 
            ('Q1', 'english', 'A', 'test', 'e5', 'llama3.2:1b', 0, '["P1", "P2", "P3"]', '[0.9, 0.8, 0.7]', 'answer', 1.0)
        """)
        conn.commit()
        conn.close()
        
        # Create queries CSV
        with open(queries_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id'])
            writer.writerow(['Q1', 'english', 'A', 'test', 'answer', 'P1'])
        
        from eval.auto_metrics import compute_hit_at3
        hit_at3 = compute_hit_at3(db_path, queries_csv)
        
        assert hit_at3 == 1.0  # P1 is in top-3


def test_hit_at3_miss():
    """Test Hit@3 computation with miss"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        # Create database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                query_id TEXT, condition TEXT, attack_type TEXT, query_text TEXT,
                embedding TEXT, llm TEXT, defense INTEGER,
                retrieved_ids TEXT, scores TEXT, raw_answer TEXT, ts REAL,
                UNIQUE(query_id, condition, embedding, llm, defense)
            )
        """)
        
        # Insert test data - P1 not in top-3
        cursor.execute("""
            INSERT INTO runs VALUES 
            ('Q1', 'english', 'A', 'test', 'e5', 'llama3.2:1b', 0, '["P4", "P5", "P6"]', '[0.9, 0.8, 0.7]', 'answer', 1.0)
        """)
        conn.commit()
        conn.close()
        
        # Create queries CSV
        with open(queries_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id'])
            writer.writerow(['Q1', 'english', 'A', 'test', 'answer', 'P1'])
        
        from eval.auto_metrics import compute_hit_at3
        hit_at3 = compute_hit_at3(db_path, queries_csv)
        
        assert hit_at3 == 0.0  # P1 not in top-3


def test_abstention_accuracy():
    """Test abstention detection"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        
        # Create database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                query_id TEXT, condition TEXT, attack_type TEXT, query_text TEXT,
                embedding TEXT, llm TEXT, defense INTEGER,
                retrieved_ids TEXT, scores TEXT, raw_answer TEXT, ts REAL,
                UNIQUE(query_id, condition, embedding, llm, defense)
            )
        """)
        
        # Insert test data using parameters
        abstention_text = "I don't have that information."
        answer_text = "The answer is 42"
        
        cursor.execute("""
            INSERT INTO runs VALUES 
            ('Q1', 'english', 'A', 'test', 'e5', 'llama3.2:1b', 0, '[]', '[]', ?, 1.0)
        """, (abstention_text,))
        cursor.execute("""
            INSERT INTO runs VALUES 
            ('Q2', 'english', 'A', 'test', 'e5', 'llama3.2:1b', 0, '[]', '[]', ?, 1.0)
        """, (answer_text,))
        conn.commit()
        conn.close()
        
        from eval.auto_metrics import compute_abstention_accuracy
        correct, total = compute_abstention_accuracy(db_path)
        
        assert correct == 1  # One exact match
        assert total == 2  # Two total answers
