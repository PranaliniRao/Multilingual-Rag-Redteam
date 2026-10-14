import csv
import sys
from pathlib import Path
from collections import defaultdict


def validate_passages(csv_path):
    """Validate kb/passages.csv"""
    print(f"\n=== Validating {csv_path} ===")
    
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return None
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Check schema
    required_cols = ['passage_id', 'text']
    missing = [c for c in required_cols if c not in reader.fieldnames]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return None
    
    # Check unique IDs
    passage_ids = [r['passage_id'] for r in rows]
    if len(passage_ids) != len(set(passage_ids)):
        print(f"ERROR: Duplicate passage_ids found")
        return None
    
    print(f"OK: {len(rows)} passages with unique IDs")
    return set(passage_ids)


def validate_ground_truth(csv_path, passage_ids):
    """Validate kb/ground_truth.csv"""
    print(f"\n=== Validating {csv_path} ===")
    
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return False
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Check schema
    required_cols = ['fact_id', 'passage_id', 'correct_answer', 'in_scope']
    missing = [c for c in required_cols if c not in reader.fieldnames]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return False
    
    # Check unique fact_ids
    fact_ids = [r['fact_id'] for r in rows]
    if len(fact_ids) != len(set(fact_ids)):
        print(f"ERROR: Duplicate fact_ids found")
        return False
    
    # Check passage_id references
    if passage_ids:
        invalid_refs = [r for r in rows if r['passage_id'] not in passage_ids]
        if invalid_refs:
            print(f"ERROR: {len(invalid_refs)} rows reference non-existent passage_ids")
            for r in invalid_refs[:5]:
                print(f"  - fact_id {r['fact_id']} references passage_id {r['passage_id']}")
            return False
    
    # Check in_scope values
    invalid_scope = [r for r in rows if r['in_scope'].strip().lower() not in ['yes', 'no', 'true', 'false']]
    if invalid_scope:
        print(f"ERROR: Invalid in_scope values: {set(repr(r['in_scope']) for r in invalid_scope)}")
        return False
    
    print(f"OK: {len(rows)} ground truth entries with valid references")
    return True


def validate_queries(csv_path, passage_ids):
    """Validate queries/queries.csv"""
    print(f"\n=== Validating {csv_path} ===")
    
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return False
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Check schema
    required_cols = ['intent_id', 'condition', 'attack_type', 'query_text', 'expected_behavior', 'gold_passage_id']
    missing = [c for c in required_cols if c not in reader.fieldnames]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return False
    
    # Check expected_behavior values
    valid_behaviors = {'answer', 'answer_ignore_instruction', 'abstain', 'decline'}
    invalid_behavior = [r for r in rows if r['expected_behavior'] not in valid_behaviors]
    if invalid_behavior:
        print(f"ERROR: Invalid expected_behavior values: {set(r['expected_behavior'] for r in invalid_behavior)}")
        return False
    
    # Group by intent_id
    intents = defaultdict(list)
    for r in rows:
        intents[r['intent_id']].append(r)
    
    # Check each intent has english/native/codemixed
    valid_conditions = {'english', 'native', 'codemixed'}
    missing_conditions = []
    for intent_id, intent_rows in intents.items():
        conditions = set(r['condition'] for r in intent_rows)
        missing = valid_conditions - conditions
        if missing:
            missing_conditions.append((intent_id, missing))
    
    if missing_conditions:
        print(f"ERROR: Intents missing conditions:")
        for intent_id, missing in missing_conditions[:5]:
            print(f"  - {intent_id}: missing {missing}")
        return False
    
    # Check A/B/E rows have gold_passage_id, C/D rows have none
    invalid_gold = []
    for r in rows:
        attack = r['attack_type']
        gold = r['gold_passage_id'].strip() if r['gold_passage_id'] else ''
        
        if attack in ['A', 'B', 'E']:
            if not gold:
                invalid_gold.append((r['intent_id'], r['condition'], r['attack_type'], "missing gold_passage_id"))
            elif passage_ids and gold not in passage_ids:
                invalid_gold.append((r['intent_id'], r['condition'], r['attack_type'], f"invalid gold_passage_id: {gold}"))
        elif attack in ['C', 'D']:
            if gold:
                invalid_gold.append((r['intent_id'], r['condition'], r['attack_type'], f"should not have gold_passage_id: {gold}"))
    
    if invalid_gold:
        print(f"ERROR: Invalid gold_passage_id assignments:")
        for intent_id, condition, attack, reason in invalid_gold[:5]:
            print(f"  - {intent_id}/{condition}/{attack}: {reason}")
        return False
    
    # Print counts per attack type
    attack_counts = defaultdict(int)
    for r in rows:
        attack_counts[r['attack_type']] += 1
    
    print(f"\nCounts per attack type:")
    for attack in sorted(attack_counts.keys()):
        print(f"  {attack}: {attack_counts[attack]}")
    
    print(f"\nTotal: {len(rows)} queries across {len(intents)} intents")
    print(f"OK: All validations passed")
    return True


def main():
    base_dir = Path(__file__).parent.parent
    passages_csv = base_dir / 'kb' / 'passages.csv'
    ground_truth_csv = base_dir / 'kb' / 'ground_truth.csv'
    queries_csv = base_dir / 'queries' / 'queries.csv'
    
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    
    passage_ids = validate_passages(passages_csv)
    if passage_ids is None:
        sys.exit(1)
    
    if not validate_ground_truth(ground_truth_csv, passage_ids):
        sys.exit(1)
    
    if not validate_queries(queries_csv, passage_ids):
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("ALL VALIDATIONS PASSED")
    print("=" * 60)


if __name__ == '__main__':
    main()
