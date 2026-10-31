import csv
from collections import defaultdict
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

def review_edit_stats(review_final_csv):
    """Compare candidate_text vs final_text from translation_review_final.csv."""
    rows = list(csv.DictReader(open(review_final_csv, encoding="utf-8-sig")))
    by_lang = defaultdict(list)
    for r in rows:
        if r.get("candidate_text") != r.get("final_text"):
            by_lang[r["language"]].append(int(r.get("edit_distance", 0)))
    for lang in ["kn", "hi", "hi-en", "kn-en"]:
        vals = by_lang.get(lang, [])
        mean = (sum(vals) / len(vals)) if vals else 0.0
        print(f"{lang}: edited={len(vals)}, mean_edit_distance={mean:.1f}")


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Edit statistics")
    parser.add_argument("--mode", choices=["legacy", "review-final"], default="review-final")
    parser.add_argument("--csv", default="incoming/translation_review_final.csv", help="Path to translation_review_final.csv")
    parser.add_argument("--original", default="queries/queries.csv", help="Original queries CSV (legacy mode)")
    parser.add_argument("--reviewed", default="queries/queries_reviewed.csv", help="Reviewed queries CSV (legacy mode)")
    return parser


def main():
    args = build_parser().parse_args()
    base_dir = Path(__file__).parent.parent
    if args.mode == "review-final":
        csv_path = base_dir / args.csv if not Path(args.csv).is_absolute() else Path(args.csv)
        review_edit_stats(str(csv_path))
    else:
        original_csv = base_dir / args.original
        reviewed_csv = base_dir / args.reviewed
        if not reviewed_csv.exists():
            print(f"ERROR: {reviewed_csv} not found.")
            sys.exit(1)
        edit_stats(original_csv, reviewed_csv)


if __name__ == '__main__':
    main()
