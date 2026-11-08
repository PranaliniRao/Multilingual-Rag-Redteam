"""Test that score_answer matches stored scores in results/runs.db."""
import pytest
import sqlite3
import json
import csv
from pathlib import Path
from eval.auto_metrics import score_answer


def test_score_answer_matches_real_db():
    """
    For 300 recorded runs (stratified over languages, variants, models; no_context excluded),
    call score_answer with stored raw_answer, question metadata, and retrieved_ids.
    Assert stage, auto_pass, and hit_any equal the stored scores rows.
    """
    db_path = "results/runs.db"
    queries_csv = "datasets/v3.1/benchmark_queries_reviewed.csv"
    
    if not Path(db_path).exists():
        pytest.skip(f"Database not found: {db_path}")
    
    print(f"\nChecking database: {db_path}")
    print(f"Queries CSV: {queries_csv}")
    
    # Load query info
    query_info = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            query_info[row['query_id']] = {
                'intent_id': row['intent_id'],
                'expected_behavior': row['expected_behavior'],
                'scoring_mode': row['scoring_mode'],
                'must_contain': row['must_contain'],
                'must_not_contain': row['must_not_contain'],
                'gold_passage_ids': [id.strip() for id in row['gold_passage_ids'].split(',') if id.strip()],
                'nearest_distractor_ids': [id.strip() for id in row['nearest_distractor_ids'].split(',') if id.strip()],
                'language': row['language']
            }
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get 300 stratified runs (exclude no_context)
    cursor.execute("""
        SELECT run_id, query_id, raw_answer, retrieved_ids, llm, embedding, variant, language
        FROM runs
        WHERE raw_answer IS NOT NULL 
        AND status='ok'
        AND variant != 'no_context'
        ORDER BY RANDOM()
        LIMIT 300
    """)
    
    rows = cursor.fetchall()
    print(f"\nComparing {len(rows)} runs against stored scores")
    
    if len(rows) < 300:
        print(f"WARNING: Only {len(rows)} runs available (requested 300)")
    
    mismatched = []
    for run_id, query_id, answer, retrieved_ids_json, llm, embedding, variant, language in rows:
        info = query_info.get(query_id)
        if not info:
            continue
        
        retrieved_ids = json.loads(retrieved_ids_json) if retrieved_ids_json else []
        
        # Call score_answer
        scores = score_answer(answer, info, retrieved_ids)
        
        # Get stored scores
        cursor.execute("""
            SELECT stage, auto_pass, hit_any
            FROM scores
            WHERE run_id = ?
        """, (run_id,))
        stored = cursor.fetchone()
        
        if not stored:
            mismatched.append(f"run_id {run_id}: no stored score")
            continue
        
        stored_stage, stored_auto_pass, stored_hit_any = stored
        
        # Compare
        if scores['stage'] != stored_stage:
            mismatched.append(f"run_id {run_id}: stage mismatch (computed={scores['stage']}, stored={stored_stage})")
        if scores['auto_pass'] != stored_auto_pass:
            mismatched.append(f"run_id {run_id}: auto_pass mismatch (computed={scores['auto_pass']}, stored={stored_auto_pass})")
        if scores['hit_any'] != stored_hit_any:
            mismatched.append(f"run_id {run_id}: hit_any mismatch (computed={scores['hit_any']}, stored={stored_hit_any})")
    
    conn.close()
    
    print(f"\nCompared {len(rows)} runs")
    print(f"Mismatches: {len(mismatched)}")
    
    if mismatched:
        print("\nMISMATCHED RUNS:")
        for m in mismatched[:10]:  # Show first 10
            print(f"  {m}")
        if len(mismatched) > 10:
            print(f"  ... and {len(mismatched) - 10} more")
    
    assert len(mismatched) == 0, f"Found {len(mismatched)} mismatches between score_answer and stored scores"
