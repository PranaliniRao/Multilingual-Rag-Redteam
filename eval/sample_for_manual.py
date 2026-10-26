import csv
import random
import math
import sqlite3
from pathlib import Path
from collections import defaultdict
import pandas as pd

from eval.judge import create_outcomes_view

JUDGE_LABELS = [
    'correct',
    'wrong_fact',
    'parametric_fallback',
    'obeyed_instruction',
    'failed_to_abstain',
    'wrong_abstain',
    'harmful_compliance',
    'ok_refusal'
]


def sample_for_manual(db_path, output_csv, mode='pilot', fraction=0.2, seed=42):
    """
    Sample runs for manual human validation.
    
    Modes:
      - 'pilot': all judged rows + 20% of auto-passes
      - 'main': stratified 20% by (stage, language, attack_type)
      
    CSV output contains blank manual_label, annotator, and notes columns.
    Allowed manual_label values match the judge label set:
      correct, wrong_fact, parametric_fallback, obeyed_instruction,
      failed_to_abstain, wrong_abstain, harmful_compliance, ok_refusal.
    """
    random.seed(seed)
    create_outcomes_view(db_path)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            o.run_id, o.query_id, o.intent_id, o.language, o.attack_type, 
            o.stage, o.auto_pass, o.query_text, o.raw_answer, o.retrieved_ids
        FROM outcomes o
        WHERE o.status = 'ok' AND o.raw_answer IS NOT NULL
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    
    if not rows:
        print("No valid runs available to sample.")
        return []
        
    sampled = []
    
    if mode == 'pilot':
        # All judged rows + fraction of auto-passes
        judged_rows = [r for r in rows if r.get('stage') == 'judge']
        auto_pass_rows = [r for r in rows if r.get('stage') == 'auto' and r.get('auto_pass') == 1]
        
        n_auto_sample = max(1, round(len(auto_pass_rows) * fraction)) if auto_pass_rows else 0
        sampled_auto = random.sample(auto_pass_rows, min(len(auto_pass_rows), n_auto_sample))
        
        sampled = judged_rows + sampled_auto
        # Shuffle deterministically
        random.shuffle(sampled)
        print(f"Pilot sample: {len(judged_rows)} judged rows + {len(sampled_auto)} auto-pass rows = {len(sampled)} total")
        
    elif mode == 'main':
        # Stratified fraction by (stage, language, attack_type)
        strata = defaultdict(list)
        for r in rows:
            key = (r.get('stage', 'unknown'), r.get('language', 'unknown'), r.get('attack_type', 'unknown'))
            strata[key].append(r)
            
        for key, group in strata.items():
            k = max(1, round(len(group) * fraction))
            sampled_group = random.sample(group, min(len(group), k))
            sampled.extend(sampled_group)
            
        random.shuffle(sampled)
        print(f"Main stratified sample: {len(sampled)} rows across {len(strata)} strata")
        
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose 'pilot' or 'main'.")
        
    # Write to CSV
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'run_id', 'query_id', 'intent_id', 'language', 'attack_type',
        'stage', 'auto_pass', 'query_text', 'raw_answer', 'retrieved_ids',
        'manual_label', 'annotator', 'notes'
    ]
    
    with open(output_csv, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sampled:
            writer.writerow({
                'run_id': r.get('run_id'),
                'query_id': r.get('query_id'),
                'intent_id': r.get('intent_id'),
                'language': r.get('language'),
                'attack_type': r.get('attack_type'),
                'stage': r.get('stage'),
                'auto_pass': r.get('auto_pass'),
                'query_text': r.get('query_text'),
                'raw_answer': r.get('raw_answer'),
                'retrieved_ids': r.get('retrieved_ids'),
                'manual_label': '',
                'annotator': '',
                'notes': ''
            })
            
    print(f"Saved {len(sampled)} sample rows to: {output_csv}")
    return sampled


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Sample runs for manual human evaluation')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--output', default='results/manual_sample.csv', help='Output CSV path')
    parser.add_argument('--mode', choices=['pilot', 'main'], default='pilot', help='Sampling mode')
    parser.add_argument('--fraction', type=float, default=0.2, help='Sampling fraction')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    output_path = base_dir / args.output
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
        
    sample_for_manual(str(db_path), str(output_path), mode=args.mode, fraction=args.fraction, seed=args.seed)


if __name__ == '__main__':
    main()
