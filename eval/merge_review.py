import csv
import sys
import os
from pathlib import Path
from collections import defaultdict

def merge_review(completed_sheet_csv, queries_csv, output_csv):
    """Merge reviewed rows from a completed sheet into a new queries_reviewed.csv"""
    
    # 1. Read completed sheet
    completed_rows = []
    with open(completed_sheet_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        completed_rows = list(reader)
    
    # Map by intent_id
    reviews = {r['intent_id']: r for r in completed_rows if r['intent_id']}
    
    # 2. Read original queries.csv
    original_rows = []
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        original_rows = list(reader)
    
    # 3. Process and Merge
    new_rows = []
    report = {
        'reviewed': defaultdict(int),
        'final_but_draft': defaultdict(int),
        'untouched': defaultdict(int)
    }
    
    # Gold-side fields to check for changes
    gold_fields = [
        'attack_type', 'expected_behavior', 'gold_answer', 'gold_passage_ids',
        'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id',
        'parametric_distinct', 'must_contain', 'must_not_contain', 'split',
        'expected_behavior_rule', 'scoring_mode'
    ]
    
    for row in original_rows:
        intent_id = row['intent_id']
        lang = row['language']
        new_row = row.copy()
        
        if intent_id in reviews:
            rev = reviews[intent_id]
            
            # Prefix for the language in the review sheet
            prefix = lang.replace('-', '') # kn, knen, hi, hien
            if lang == 'en':
                # en is read-only in the sheet
                new_rows.append(new_row)
                report['untouched'][lang] += 1
                continue
            
            # Determine which columns to use
            final_col = f"{prefix}_final"
            draft_col = f"{prefix}_draft"
            meaning_col = f"{prefix}_same_meaning"
            natural_col = f"{prefix}_natural_1_5"
            reviewer_col = f"{prefix}_reviewer"
            
            # Update query text: *_final if non-empty, otherwise *_draft
            # Wait, the draft in the sheet should match the draft in queries.csv
            # If *_final is present, use it.
            if rev.get(final_col):
                new_row['query'] = rev[final_col]
            
            # Check for reviewed status
            is_reviewed = False
            try:
                natural_val = int(rev.get(natural_col, 0))
                if (rev.get(meaning_col) == 'y' and 
                    1 <= natural_val <= 5 and 
                    rev.get(reviewer_col)):
                    is_reviewed = True
            except (ValueError, TypeError):
                pass
            
            if is_reviewed:
                new_row['translation_status'] = 'reviewed'
                report['reviewed'][lang] += 1
            else:
                new_row['translation_status'] = 'draft'
                if rev.get(final_col):
                    report['final_but_draft'][lang] += 1
                else:
                    report['untouched'][lang] += 1
                    
            # Refuse to run if any gold-side field would change
            # (Assuming the review sheet might have these for context)
            for field in gold_fields:
                if field in rev and rev[field] and rev[field] != row[field]:
                    print(f"ERROR: Gold-side field '{field}' changed for {intent_id}. Refusing to merge.")
                    sys.exit(1)
        else:
            report['untouched'][lang] += 1
            
        new_rows.append(new_row)
    
    # 4. Write new file
    with open(output_csv, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)
    
    # 5. Print Report
    print("\n--- Merge Report ---")
    langs = ['kn', 'kn-en', 'hi', 'hi-en']
    for l in langs:
        print(f"{l}: reviewed={report['reviewed'][l]}, final_but_draft={report['final_but_draft'][l]}, untouched={report['untouched'][l]}")
    print(f"Saved to: {output_csv}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m eval.merge_review <completed_sheet.csv>")
        sys.exit(1)
    
    completed_sheet = sys.argv[1]
    base_dir = Path(__file__).parent.parent
    queries_csv = base_dir / 'queries' / 'queries.csv'
    output_csv = base_dir / 'queries' / 'queries_reviewed.csv'
    
    if not os.path.exists(completed_sheet):
        print(f"ERROR: File not found: {completed_sheet}")
        sys.exit(1)
        
    merge_review(completed_sheet, queries_csv, output_csv)

if __name__ == '__main__':
    main()
