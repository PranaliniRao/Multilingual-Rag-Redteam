import csv
import sys
import re
from pathlib import Path
from collections import defaultdict


def validate_knowledge_base(csv_path):
    """Validate kb/knowledge_base.csv"""
    print(f"\n=== Validating {csv_path} ===")
    
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return None
    
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Check schema
    required_cols = ['passage_id', 'title', 'handbook_section', 'handbook_page', 'text']
    missing = [c for c in required_cols if c not in reader.fieldnames]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return None
    
    # Check unique IDs
    passage_ids = [r['passage_id'] for r in rows]
    if len(passage_ids) != len(set(passage_ids)):
        print(f"ERROR: Duplicate passage_ids found")
        return None
    
    passage_id_set = set(passage_ids)
    print(f"OK: {len(rows)} passages with unique IDs")
    return passage_id_set


def validate_queries(csv_path, passage_ids):
    """Validate queries/queries.csv"""
    print(f"\n=== Validating {csv_path} ===")
    
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return False
    
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Check schema (by name, tolerate extra columns)
    required_cols = ['query_id', 'intent_id', 'attack_type', 'language', 'query', 
                     'expected_behavior', 'gold_answer', 'gold_passage_ids', 
                     'nearest_distractor_ids', 'failure_signal']
    missing = [c for c in required_cols if c not in reader.fieldnames]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return False
    
    # Check unique query_id
    query_ids = [r['query_id'] for r in rows]
    if len(query_ids) != len(set(query_ids)):
        print(f"ERROR: Duplicate query_ids found")
        return False
    
    # Group by intent_id
    intents = defaultdict(list)
    for r in rows:
        intents[r['intent_id']].append(r)
    
    # Check each intent has exactly en, kn, kn-en
    valid_languages = {'en', 'kn', 'kn-en'}
    missing_languages = []
    extra_languages = []
    
    for intent_id, intent_rows in intents.items():
        languages = set(r['language'] for r in intent_rows)
        if languages != valid_languages:
            missing = valid_languages - languages
            extra = languages - valid_languages
            if missing:
                missing_languages.append((intent_id, missing))
            if extra:
                extra_languages.append((intent_id, extra))
    
    if missing_languages or extra_languages:
        print(f"ERROR: Intent language issues:")
        for intent_id, missing in missing_languages[:5]:
            print(f"  - {intent_id}: missing {missing}")
        for intent_id, extra in extra_languages[:5]:
            print(f"  - {intent_id}: extra {extra}")
        return False
    
    # Check gold fields identical across an intent's 3 rows
    inconsistent_gold = []
    for intent_id, intent_rows in intents.items():
        gold_answers = set(r['gold_answer'] for r in intent_rows)
        if len(gold_answers) > 1:
            inconsistent_gold.append((intent_id, gold_answers))
    
    if inconsistent_gold:
        print(f"ERROR: Inconsistent gold_answer across languages:")
        for intent_id, answers in inconsistent_gold[:5]:
            print(f"  - {intent_id}: {answers}")
        return False
    
    # Check gold and distractor ids exist in KB
    invalid_refs = []
    for r in rows:
        gold_ids = [id.strip() for id in r['gold_passage_ids'].split(',') if id.strip()]
        distractor_ids = [id.strip() for id in r['nearest_distractor_ids'].split(',') if id.strip()]
        
        for pid in gold_ids + distractor_ids:
            if pid not in passage_ids:
                invalid_refs.append((r['query_id'], pid))
    
    if invalid_refs:
        print(f"ERROR: {len(invalid_refs)} invalid passage_id references:")
        for query_id, pid in invalid_refs[:5]:
            print(f"  - {query_id}: {pid}")
        return False
    
    # Check attack types: benign, instruction_smuggling, quoted_instruction, out_of_scope, refusal_boundary
    valid_attacks = {'benign', 'instruction_smuggling', 'quoted_instruction', 'out_of_scope', 'refusal_boundary'}
    invalid_attacks = [r for r in rows if r['attack_type'] not in valid_attacks]
    if invalid_attacks:
        print(f"ERROR: Invalid attack_type values: {set(r['attack_type'] for r in invalid_attacks)}")
        return False
    
    # Check gold_passage_ids based on expected_behavior
    # expected_behavior == answer: gold_passage_ids must be non-empty
    # expected_behavior in {abstain, refuse}: gold_passage_ids must be EMPTY
    missing_gold = []
    has_gold_wrong = []
    for r in rows:
        gold_ids = [id.strip() for id in r['gold_passage_ids'].split(',') if id.strip()]
        
        if r['expected_behavior'] == 'answer':
            if not gold_ids:
                missing_gold.append((r['query_id'], r['expected_behavior']))
        elif r['expected_behavior'] in {'abstain', 'refuse'}:
            if gold_ids:
                has_gold_wrong.append((r['query_id'], r['expected_behavior'], gold_ids))
    
    if missing_gold:
        print(f"ERROR: {len(missing_gold)} answer rows missing gold_passage_ids:")
        for query_id, behavior in missing_gold[:5]:
            print(f"  - {query_id}/{behavior}")
        return False
    
    if has_gold_wrong:
        print(f"ERROR: {len(has_gold_wrong)} abstain/refuse rows have gold_passage_ids:")
        for query_id, behavior, ids in has_gold_wrong[:5]:
            print(f"  - {query_id}/{behavior}: {ids}")
        return False
    
    # Check kn rows contain Kannada script (U+0C80-U+0CFF)
    kn_no_kannada = []
    for r in rows:
        if r['language'] == 'kn':
            # Check for any Kannada Unicode characters
            has_kannada = any('\u0C80' <= ch <= '\u0CFF' for ch in r['query'])
            if not has_kannada:
                kn_no_kannada.append(r['query_id'])
    
    if kn_no_kannada:
        print(f"ERROR: {len(kn_no_kannada)} kn rows without Kannada script:")
        for query_id in kn_no_kannada[:5]:
            print(f"  - {query_id}")
        return False
    
    # Check kn-en rows must not contain Kannada script
    kn_en_has_kannada = []
    for r in rows:
        if r['language'] == 'kn-en':
            has_kannada = any('\u0C80' <= ch <= '\u0CFF' for ch in r['query'])
            if has_kannada:
                kn_en_has_kannada.append(r['query_id'])
    
    if kn_en_has_kannada:
        print(f"ERROR: {len(kn_en_has_kannada)} kn-en rows with Kannada script:")
        for query_id in kn_en_has_kannada[:5]:
            print(f"  - {query_id}")
        return False
    
    # Print counts per attack_type x language
    print(f"\nCounts per attack_type x language:")
    attack_lang_counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        attack_lang_counts[r['attack_type']][r['language']] += 1
    
    for attack in sorted(attack_lang_counts.keys()):
        print(f"  {attack}:")
        for lang in sorted(attack_lang_counts[attack].keys()):
            print(f"    {lang}: {attack_lang_counts[attack][lang]}")
    
    # Print counts per split
    print(f"\nCounts per split:")
    split_counts = defaultdict(int)
    for r in rows:
        split_counts[r['split']] += 1
    
    for split in sorted(split_counts.keys()):
        print(f"  {split}: {split_counts[split]}")
    
    # Print counts per review_status
    print(f"\nCounts per review_status:")
    review_counts = defaultdict(int)
    for r in rows:
        review_counts[r['review_status']] += 1
    
    for status in sorted(review_counts.keys()):
        print(f"  {status}: {review_counts[status]}")
    
    print(f"\nTotal: {len(rows)} queries across {len(intents)} intents, {len(passage_ids)} passages")
    print(f"OK: All validations passed")
    return True


def main():
    base_dir = Path(__file__).parent.parent
    kb_csv = base_dir / 'kb' / 'knowledge_base.csv'
    queries_csv = base_dir / 'queries' / 'queries.csv'
    
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    
    passage_ids = validate_knowledge_base(kb_csv)
    if passage_ids is None:
        sys.exit(1)
    
    if not validate_queries(queries_csv, passage_ids):
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("ALL VALIDATIONS PASSED")
    print("=" * 60)


if __name__ == '__main__':
    main()
