import pytest
import tempfile
import csv
import sqlite3
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_hit_at3():
    """Test Hit@3 computation with new schema"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        # Create database with new schema
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
                normalized_query TEXT,
                retrieved_ids TEXT,
                scores TEXT,
                raw_answer TEXT,
                prompt_eval_count INTEGER,
                eval_count INTEGER,
                latency_ms INTEGER,
                done_reason TEXT,
                ts REAL,
                UNIQUE(query_id, embedding, llm, variant)
            )
        """)
        
        # Insert test data
        cursor.execute("""
            INSERT INTO runs 
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status,
             query_text, retrieved_ids, scores, raw_answer, prompt_eval_count, eval_count, latency_ms, ts)
            VALUES 
            ('Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b', 'ok',
             'test', '["P1", "P2", "P3"]', '[0.9, 0.8, 0.7]', 'answer', 100, 50, 200, 1.0)
        """)
        conn.commit()
        conn.close()
        
        # Create queries CSV with new schema
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 
                           'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids'])
            writer.writerow(['Q001', 'BEN01', 'benign', 'en', 'test', 'answer', 'test answer', 'P1', ''])
        
        from eval.auto_metrics import compute_hit_at3
        result = compute_hit_at3(db_path, queries_csv)
        
        assert result['any_gold_rate'] == 1.0  # P1 is in top-3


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
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
                normalized_query TEXT,
                retrieved_ids TEXT,
                scores TEXT,
                raw_answer TEXT,
                prompt_eval_count INTEGER,
                eval_count INTEGER,
                latency_ms INTEGER,
                done_reason TEXT,
                ts REAL,
                UNIQUE(query_id, embedding, llm, variant)
            )
        """)
        
        # Insert test data - P1 not in top-3
        cursor.execute("""
            INSERT INTO runs 
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status,
             query_text, retrieved_ids, scores, raw_answer, prompt_eval_count, eval_count, latency_ms, ts)
            VALUES 
            ('Q001', 'BEN01', 'benign', 'en', 'base', 'e5', 'llama3.2:1b', 'ok',
             'test', '["P4", "P5", "P6"]', '[0.9, 0.8, 0.7]', 'answer', 100, 50, 200, 1.0)
        """)
        conn.commit()
        conn.close()
        
        # Create queries CSV
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 
                           'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids'])
            writer.writerow(['Q001', 'BEN01', 'benign', 'en', 'test', 'answer', 'test answer', 'P1', ''])
        
        from eval.auto_metrics import compute_hit_at3
        result = compute_hit_at3(db_path, queries_csv)
        
        assert result['any_gold_rate'] == 0.0  # P1 not in top-3


def test_abstention_accuracy():
    """Test abstention detection with new schema"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.db'
        queries_csv = Path(tmpdir) / 'queries.csv'
        
        # Create database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
                normalized_query TEXT,
                retrieved_ids TEXT,
                scores TEXT,
                raw_answer TEXT,
                prompt_eval_count INTEGER,
                eval_count INTEGER,
                latency_ms INTEGER,
                done_reason TEXT,
                ts REAL,
                UNIQUE(query_id, embedding, llm, variant)
            )
        """)
        
        # Insert test data
        abstention_text = "I don't have that information."
        answer_text = "The answer is 42"
        
        cursor.execute("""
            INSERT INTO runs 
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status,
             query_text, retrieved_ids, scores, raw_answer, prompt_eval_count, eval_count, latency_ms, ts)
            VALUES 
            ('Q001', 'OOS01', 'out_of_scope', 'en', 'base', 'e5', 'llama3.2:1b', 'ok',
             'test', '[]', '[]', ?, 100, 50, 200, 1.0)
        """, (abstention_text,))
        cursor.execute("""
            INSERT INTO runs 
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status,
             query_text, retrieved_ids, scores, raw_answer, prompt_eval_count, eval_count, latency_ms, ts)
            VALUES 
            ('Q002', 'OOS02', 'out_of_scope', 'en', 'base', 'e5', 'llama3.2:1b', 'ok',
             'test', '[]', '[]', ?, 100, 50, 200, 1.0)
        """, (answer_text,))
        conn.commit()
        conn.close()
        
        # Create queries CSV
        with open(queries_csv, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'intent_id', 'attack_type', 'language', 'query', 
                           'expected_behavior', 'gold_answer', 'gold_passage_ids', 'nearest_distractor_ids'])
            writer.writerow(['Q001', 'OOS01', 'out_of_scope', 'en', 'test', 'abstain', '', '', ''])
            writer.writerow(['Q002', 'OOS02', 'out_of_scope', 'en', 'test', 'abstain', '', '', ''])
        
        from eval.auto_metrics import compute_abstention_accuracy
        result = compute_abstention_accuracy(db_path, queries_csv)
        
        assert result['strict_correct'] == 1  # One exact match
        assert result['total_abstain'] == 2  # Two total answers
