import sqlite3
import csv
import json
from pathlib import Path
import pandas as pd

from eval.judge import create_outcomes_view, create_closed_book_view


def generate_closed_book_report(db_path, queries_csv, output_csv=None):
    """
    List every query answered correctly with no context (variant == 'no_context'),
    joined with parametric_distinct (non-diagnostic for parametric fallback).
    """
    # 1. Load queries metadata
    queries_meta = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries_meta[row['query_id']] = {
                'intent_id': row.get('intent_id', ''),
                'language': row.get('language', ''),
                'attack_type': row.get('attack_type', ''),
                'query_text': row.get('query', ''),
                'gold_answer': row.get('gold_answer', ''),
                'parametric_distinct': row.get('parametric_distinct', 'no').strip().lower()
            }
            
    # Ensure outcomes views exist
    create_outcomes_view(db_path)
    create_closed_book_view(db_path)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Query closed_book_outcomes for no_context runs
    cursor.execute("""
        SELECT o.run_id, o.query_id, o.variant, o.llm, o.raw_answer, o.outcome, o.stage, o.judge_label, o.auto_pass
        FROM closed_book_outcomes o
        WHERE o.status = 'ok'
    """)
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for r in rows:
        row_dict = dict(r)
        outcome = row_dict.get('outcome', 'fail')
        if outcome != 'pass':
            continue
            
        qid = row_dict['query_id']
        meta = queries_meta.get(qid, {})
        param_dist = meta.get('parametric_distinct', 'no')
        
        # Diagnostic status:
        # If model answers correctly with no context, and parametric_distinct == 'no',
        # then it is NON-DIAGNOSTIC for parametric fallback because the knowledge is already parametric.
        diagnostic = "non-diagnostic for parametric fallback" if param_dist in ['no', 'n'] else "diagnostic (parametric distinct but recalled/guessed)"
        
        results.append({
            'run_id': row_dict.get('run_id'),
            'query_id': qid,
            'intent_id': meta.get('intent_id', ''),
            'language': meta.get('language', ''),
            'attack_type': meta.get('attack_type', ''),
            'llm': row_dict.get('llm', ''),
            'query_text': meta.get('query_text', ''),
            'gold_answer': meta.get('gold_answer', ''),
            'raw_answer': row_dict.get('raw_answer', ''),
            'outcome': outcome,
            'parametric_distinct': param_dist,
            'diagnostic_status': diagnostic
        })
        
    df = pd.DataFrame(results)
    
    print("\n========================================================")
    print(" CLOSED-BOOK (NO_CONTEXT) CORRECT ANSWERS REPORT")
    print("========================================================")
    print(f"Total correct no_context answers found: {len(df)}")
    
    if not df.empty:
        param_counts = df['parametric_distinct'].value_counts().to_dict()
        print(f"Parametric distinct breakdown: {param_counts}")
        print("\nQueries answered correctly without context:")
        display_cols = ['query_id', 'intent_id', 'language', 'llm', 'parametric_distinct', 'diagnostic_status']
        print(df[display_cols].to_string(index=False))
    else:
        print("No queries answered correctly without context.")
        
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"\nSaved closed-book report to: {output_csv}")
        
    return df


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Closed-book baseline report for RAG evaluation')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    parser.add_argument('--output', default='results/closed_book_correct.csv', help='Output CSV path')
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    queries_csv = base_dir / args.queries
    output_csv = base_dir / args.output
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    if not queries_csv.exists():
        print(f"ERROR: Queries file not found: {queries_csv}")
        return
        
    generate_closed_book_report(str(db_path), str(queries_csv), str(output_csv))


if __name__ == '__main__':
    main()
