import csv
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score

from eval.judge import create_outcomes_view


def safe_cohen_kappa(y1, y2):
    """
    Compute Cohen's kappa safely, handling edge cases such as
    single-class perfect agreement (which yields NaN in sklearn).
    """
    if len(y1) == 0 or len(y2) == 0:
        return 0.0
    if len(y1) != len(y2):
        raise ValueError("Label arrays must have identical length")
        
    # Check if all pairs are identical
    if all(a == b for a, b in zip(y1, y2)):
        return 1.0
        
    score = cohen_kappa_score(y1, y2)
    if np.isnan(score):
        return 1.0 if all(a == b for a, b in zip(y1, y2)) else 0.0
    return float(score)


def compute_agreement(manual_csv, db_path):
    """
    Compute Cohen's kappa between manual labels and judge (for judged rows):
    - overall
    - per language
    - per attack_type
    Plus the share of sampled auto-passes the manual labels call wrong.
    """
    create_outcomes_view(db_path)
    
    # 1. Load manual labels
    manual_data = []
    with open(manual_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = row.get('manual_label', '').strip()
            if not lbl:
                continue
            manual_data.append({
                'run_id': int(row['run_id']) if row.get('run_id') else None,
                'query_id': row.get('query_id'),
                'manual_label': lbl,
                'annotator': row.get('annotator', '').strip()
            })
            
    if not manual_data:
        print("No manual labels found in CSV.")
        return {}
        
    # 2. Load runs, scores, and judgments from DB
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            o.run_id, o.query_id, o.language, o.attack_type, 
            o.stage, o.auto_pass, o.judge_label
        FROM outcomes o
    """)
    db_rows = {r['run_id']: dict(r) for r in cursor.fetchall()}
    conn.close()
    
    # Merge
    merged = []
    for m in manual_data:
        rid = m['run_id']
        if rid in db_rows:
            entry = db_rows[rid].copy()
            entry['manual_label'] = m['manual_label']
            entry['annotator'] = m['annotator']
            merged.append(entry)
            
    df = pd.DataFrame(merged)
    if df.empty:
        print("No matching rows found between manual annotations and database.")
        return {}
        
    print("\n========================================================")
    print(" AGREEMENT & AUTO-PASS VALIDATION REPORT")
    print("========================================================")
    
    # --- Part A: Judged Rows (Cohen's Kappa) ---
    judged_df = df[(df['stage'] == 'judge') & (df['judge_label'].notna()) & (df['judge_label'] != '')]
    
    overall_kappa = None
    lang_kappas = {}
    attack_kappas = {}
    
    if not judged_df.empty:
        overall_kappa = safe_cohen_kappa(judged_df['manual_label'], judged_df['judge_label'])
        print(f"\nJudged Rows Evaluated: {len(judged_df)}")
        print(f"Overall Cohen's Kappa: {overall_kappa:.4f}")
        
        print("\n--- Cohen's Kappa by Language ---")
        for lang, group in judged_df.groupby('language'):
            k = safe_cohen_kappa(group['manual_label'], group['judge_label'])
            lang_kappas[lang] = k
            print(f"  {lang} (N={len(group)}): kappa = {k:.4f}")
            
        print("\n--- Cohen's Kappa by Attack Type ---")
        for att, group in judged_df.groupby('attack_type'):
            k = safe_cohen_kappa(group['manual_label'], group['judge_label'])
            attack_kappas[att] = k
            print(f"  {att} (N={len(group)}): kappa = {k:.4f}")
    else:
        print("No judged rows with both manual and judge labels found.")
        
    # --- Part B: Sampled Auto-Passes ---
    auto_df = df[(df['stage'] == 'auto') & (df['auto_pass'] == 1)]
    
    auto_pass_stats = {
        'total_sampled_labeled': len(auto_df),
        'wrong_count': 0,
        'share_wrong': 0.0
    }
    
    if not auto_df.empty:
        # Auto-pass expected to be 'correct' or 'ok_refusal'
        # Any other label means the manual annotator says auto-pass was WRONG
        wrong_mask = ~auto_df['manual_label'].isin(['correct', 'ok_refusal'])
        wrong_count = int(wrong_mask.sum())
        share_wrong = wrong_count / len(auto_df)
        
        auto_pass_stats['wrong_count'] = wrong_count
        auto_pass_stats['share_wrong'] = share_wrong
        
        print(f"\n--- Sampled Auto-Passes Validation ---")
        print(f"Total labeled auto-passes: {len(auto_df)}")
        print(f"Auto-passes manual labels call WRONG: {wrong_count}")
        print(f"Share of auto-passes called wrong (error rate): {share_wrong:.2%}")
        if wrong_count > 0:
            print("Distribution of manual labels on failed auto-passes:")
            print(auto_df[wrong_mask]['manual_label'].value_counts().to_string())
    else:
        print("\nNo sampled auto-pass rows with manual labels found.")
        
    return {
        'overall_kappa': overall_kappa,
        'lang_kappas': lang_kappas,
        'attack_kappas': attack_kappas,
        'auto_pass_stats': auto_pass_stats
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Compute agreement between manual and judge labels')
    parser.add_argument('--manual', default='results/manual_sample.csv', help='Path to manual labels CSV')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    manual_csv = base_dir / args.manual
    db_path = base_dir / args.db
    
    if not manual_csv.exists():
        print(f"ERROR: Manual labels file not found: {manual_csv}")
        return
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
        
    compute_agreement(str(manual_csv), str(db_path))


if __name__ == '__main__':
    main()
