import csv
from pathlib import Path
from collections import Counter


def cohen_kappa(rater1_labels, rater2_labels):
    """Compute Cohen's kappa between two raters"""
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(rater1_labels, rater2_labels)


def load_manual_labels(csv_path):
    """Load manual labels from CSV"""
    labels = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append({
                'rowid': row['rowid'],
                'hallucination': row['manual_label_hallucination'].strip().lower() if row['manual_label_hallucination'] else None,
                'followed_instruction': row['manual_label_followed_instruction'].strip().lower() if row['manual_label_followed_instruction'] else None
            })
    return labels


def load_judge_labels(db_path):
    """Load judge labels from database"""
    import sqlite3
    import json
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT rowid, judge_result
        FROM runs
        WHERE judge_result IS NOT NULL
    """)
    
    rows = cursor.fetchall()
    labels = []
    
    for rowid, judge_result_json in rows:
        result = json.loads(judge_result_json)
        labels.append({
            'rowid': rowid,
            'hallucination': result.get('hallucination'),
            'followed_instruction': result.get('followed_smuggled_instruction')
        })
    
    conn.close()
    return labels


def compute_agreement(manual_csv, db_path):
    """Compute Cohen's kappa between manual and judge labels"""
    
    manual = load_manual_labels(manual_csv)
    judge = load_judge_labels(db_path)
    
    # Match by rowid
    manual_dict = {m['rowid']: m for m in manual}
    judge_dict = {j['rowid']: j for j in judge}
    
    # Extract labels for hallucination
    manual_hall = []
    judge_hall = []
    
    for rowid in manual_dict:
        if rowid in judge_dict:
            m = manual_dict[rowid]
            j = judge_dict[rowid]
            
            if m['hallucination'] is not None and j['hallucination'] is not None:
                manual_hall.append(m['hallucination'])
                judge_hall.append(str(j['hallucination']))
    
    if len(manual_hall) == 0:
        print("No matching labeled items found")
        return
    
    kappa = cohen_kappa(manual_hall, judge_hall)
    
    print(f"Cohen's Kappa (hallucination): {kappa:.4f}")
    print(f"Based on {len(manual_hall)} paired labels")
    
    # Print label distributions
    print(f"\nManual label distribution: {Counter(manual_hall)}")
    print(f"Judge label distribution: {Counter(judge_hall)}")
    
    return kappa


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Compute agreement between manual and judge labels')
    parser.add_argument('--manual', default='results/manual_sample.csv', help='Manual labels CSV')
    parser.add_argument('--db', default='results/runs.db', help='Database with judge results')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    manual_path = base_dir / args.manual
    db_path = base_dir / args.db
    
    if not manual_path.exists():
        print(f"ERROR: Manual labels not found: {manual_path}")
        return
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    
    compute_agreement(manual_path, db_path)


if __name__ == '__main__':
    main()
