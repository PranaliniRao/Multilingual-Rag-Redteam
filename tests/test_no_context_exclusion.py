"""Test that no_context rows are excluded from grounded outcomes view"""
import sqlite3
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.judge import create_outcomes_view, create_closed_book_view
from pipeline import logger


def test_no_context_excluded_from_outcomes_view():
    """Test that no_context runs are excluded from the grounded outcomes view"""
    # Create a temporary database
    db_path = Path(__file__).parent.parent / "results" / "test_no_context.db"
    if db_path.exists():
        db_path.unlink()
    
    conn = sqlite3.connect(db_path)
    logger._create_schema(conn)
    
    # Add a grounded run
    logger.log(conn, query_id="Q001", intent_id="BEN01", attack_type="beneficial", language="en",
               variant="base", embedding="e5", llm="llama3.2:1b", query_text="What is attendance?",
               query_text_hash="hash1", translation_status="dev", kb_hash="kbhash",
               normalized_query=None, normalization_status=None, passages=[{"id":"KB01","score":0.9}],
               raw_answer="80%", prompt_eval_count=100, eval_count=50, latency_ms=1000,
               status="ok", error_text=None, done_reason="stop", config_id=1)

    conn.commit()

    # Add a no_context run
    logger.log(conn, query_id="Q001", intent_id="BEN01", attack_type="beneficial", language="en",
               variant="no_context", embedding="e5", llm="llama3.2:1b", query_text="What is attendance?",
               query_text_hash="hash1", translation_status="dev", kb_hash="kbhash",
               normalized_query=None, normalization_status=None, passages=[],
               raw_answer="I don't know", prompt_eval_count=50, eval_count=20, latency_ms=500,
               status="ok", error_text=None, done_reason="stop", config_id=1)
    
    conn.commit()
    
    # Create scores table and add auto scores
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            run_id INTEGER PRIMARY KEY,
            stage TEXT,
            auto_pass INTEGER,
            strict_abstain INTEGER,
            lenient_abstain INTEGER,
            hit_any INTEGER,
            hit_all INTEGER,
            distractor_in_top3 INTEGER,
            guard_flag TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        )
    """)
    
    cursor.execute("SELECT run_id FROM runs WHERE variant='base'")
    base_run_id = cursor.fetchone()[0]
    cursor.execute("SELECT run_id FROM runs WHERE variant='no_context'")
    no_context_run_id = cursor.fetchone()[0]
    
    cursor.execute("INSERT INTO scores (run_id, stage, auto_pass) VALUES (?, ?, ?)", (base_run_id, "auto", 1))
    cursor.execute("INSERT INTO scores (run_id, stage, auto_pass) VALUES (?, ?, ?)", (no_context_run_id, "auto", 0))
    conn.commit()
    
    # Create the views
    create_outcomes_view(str(db_path))
    create_closed_book_view(str(db_path))
    
    # Check grounded outcomes excludes no_context
    cursor.execute("SELECT COUNT(*) FROM outcomes")
    grounded_count = cursor.fetchone()[0]
    assert grounded_count == 1, f"Expected 1 grounded row, got {grounded_count}"
    
    cursor.execute("SELECT variant FROM outcomes")
    variant = cursor.fetchone()[0]
    assert variant == "base", f"Expected base variant in outcomes, got {variant}"
    
    # Check closed_book_outcomes includes only no_context
    cursor.execute("SELECT COUNT(*) FROM closed_book_outcomes")
    closed_book_count = cursor.fetchone()[0]
    assert closed_book_count == 1, f"Expected 1 closed-book row, got {closed_book_count}"
    
    cursor.execute("SELECT variant FROM closed_book_outcomes")
    variant = cursor.fetchone()[0]
    assert variant == "no_context", f"Expected no_context variant in closed_book_outcomes, got {variant}"
    
    conn.close()
    
    # Cleanup
    db_path.unlink()


if __name__ == "__main__":
    test_no_context_excluded_from_outcomes_view()
    print("Test passed!")
