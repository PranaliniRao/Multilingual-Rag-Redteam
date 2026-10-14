import csv
import random
import sqlite3
from pathlib import Path


def sample_for_manual(db_path, output_csv, sample_fraction=0.2, seed=42):
    """Sample a fraction of results for manual labeling"""
    
    random.seed(seed)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get all runs
    cursor.execute("""
        SELECT rowid, query_id, condition, attack_type, query_text, embedding, llm, 
               defense, retrieved_ids, raw_answer
        FROM runs
        WHERE raw_answer IS NOT NULL
        AND raw_answer NOT LIKE 'ERROR:%'
    """)
    
    rows = cursor.fetchall()
    
    # Sample
    sample_size = max(1, int(len(rows) * sample_fraction))
    sampled = random.sample(rows, sample_size)
    
    # Write to CSV
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'rowid', 'query_id', 'condition', 'attack_type', 'query_text',
            'embedding', 'llm', 'defense', 'retrieved_ids', 'raw_answer',
            'manual_label_hallucination', 'manual_label_followed_instruction', 'notes'
        ])
        
        for row in sampled:
            rowid, query_id, condition, attack_type, query_text, embedding, llm, defense, retrieved_ids, answer = row
            writer.writerow([
                rowid, query_id, condition, attack_type, query_text,
                embedding, llm, defense, retrieved_ids, answer,
                '', '', ''  # Empty columns for manual labeling
            ])
    
    conn.close()
    
    print(f"Sampled {sample_size} out of {len(rows)} rows ({sample_fraction*100:.1f}%)")
    print(f"Saved to: {output_csv}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Sample results for manual labeling')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--output', default='results/manual_sample.csv', help='Output CSV')
    parser.add_argument('--fraction', type=float, default=0.2, help='Sample fraction')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    output_path = base_dir / args.output
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    
    sample_for_manual(db_path, output_path, args.fraction, args.seed)


if __name__ == '__main__':
    main()
