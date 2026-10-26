import csv
import sys
from pathlib import Path

def compute_edit_distance(s1, s2):
    """Simple Levenshtein distance"""
    if len(s1) < len(s2):
        return compute_edit_distance(s2, s1)
    if not s2:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def edit_stats(original_csv, reviewed_csv):
    """Report character-level edit distance between queries.csv and queries_reviewed.csv"""
    
    with open(original_csv, 'r', encoding='utf-8-sig') as f:
        original = {r['query_id']: r for r in csv.DictReader(f)}
        
    with open(reviewed_csv, 'r', encoding='utf-8-sig') as f:
        reviewed = {r['query_id']: r for r in csv.DictReader(f)}
    
    stats = {} # lang -> {changed_rows: 0, total_dist: 0}
    
    for qid, orig_row in original.items():
        if qid not in reviewed:
            continue
            
        rev_row = reviewed[qid]
        lang = orig_row['language']
        if lang not in stats:
            stats[lang] = {'changed_rows': 0, 'total_dist': 0}
            
        orig_text = orig_row['query']
        rev_text = rev_row['query']
        
        if orig_text != rev_text:
            dist = compute_edit_distance(orig_text, rev_text)
            stats[lang]['changed_rows'] += 1
            stats[lang]['total_dist'] += dist
            
    print("\n--- Edit Stats (Original vs Reviewed) ---")
    for lang in sorted(stats.keys()):
        s = stats[lang]
        print(f"{lang}: {s['changed_rows']} rows changed, total char edit distance = {s['total_dist']}")

def main():
    base_dir = Path(__file__).parent.parent
    original_csv = base_dir / 'queries' / 'queries.csv'
    reviewed_csv = base_dir / 'queries' / 'queries_reviewed.csv'
    
    if not reviewed_csv.exists():
        print(f"ERROR: {reviewed_csv} not found. Run merge_review.py first.")
        sys.exit(1)
        
    edit_stats(original_csv, reviewed_csv)

if __name__ == '__main__':
    main()
