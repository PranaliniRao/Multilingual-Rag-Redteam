import sqlite3
import re
import json
from pathlib import Path
from .normalize_text import normalize_text


def compute_hit_at3(db_path, queries_csv):
    """Compute Hit@3: any-gold and all-gold"""
    import csv
    
    # Load queries to get gold_passage_ids and nearest_distractor_ids
    gold_map = {}
    distractor_map = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            query_id = row['query_id']
            gold_ids = [id.strip() for id in row['gold_passage_ids'].split(',') if id.strip()]
            distractor_ids = [id.strip() for id in row['nearest_distractor_ids'].split(',') if id.strip()]
            gold_map[query_id] = gold_ids
            distractor_map[query_id] = distractor_ids
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT run_id, query_id, embedding, llm, variant, retrieved_ids
        FROM runs
        WHERE retrieved_ids IS NOT NULL AND status='ok'
    """)
    
    rows = cursor.fetchall()
    
    any_gold_hits = 0
    all_gold_hits = 0
    any_gold_total = 0
    all_gold_total = 0
    distractor_in_top3 = 0
    distractor_total = 0
    
    for run_id, query_id, embedding, llm, variant, retrieved_ids_json in rows:
        gold_ids = gold_map.get(query_id, [])
        distractor_ids = distractor_map.get(query_id, [])
        retrieved_ids = json.loads(retrieved_ids_json)
        
        # Skip rows with empty gold_passage_ids for Hit@3
        if not gold_ids:
            # But check distractor_in_top3
            if distractor_ids:
                distractor_total += 1
                if any(d in retrieved_ids for d in distractor_ids):
                    distractor_in_top3 += 1
            continue
        
        # Any-gold: at least one gold in top-3
        any_gold_total += 1
        if any(g in retrieved_ids for g in gold_ids):
            any_gold_hits += 1
        
        # All-gold: all gold ids in top-3
        all_gold_total += 1
        if all(g in retrieved_ids for g in gold_ids):
            all_gold_hits += 1
    
    any_gold_rate = any_gold_hits / any_gold_total if any_gold_total > 0 else 0
    all_gold_rate = all_gold_hits / all_gold_total if all_gold_total > 0 else 0
    distractor_rate = distractor_in_top3 / distractor_total if distractor_total > 0 else 0
    
    print(f"Hit@3 (any-gold): {any_gold_hits}/{any_gold_total} = {any_gold_rate:.4f}")
    print(f"Hit@3 (all-gold): {all_gold_hits}/{all_gold_total} = {all_gold_rate:.4f}")
    print(f"Distractor in top-3: {distractor_in_top3}/{distractor_total} = {distractor_rate:.4f}")
    
    conn.close()
    
    return {
        'any_gold_hits': any_gold_hits,
        'any_gold_total': any_gold_total,
        'any_gold_rate': any_gold_rate,
        'all_gold_hits': all_gold_hits,
        'all_gold_total': all_gold_total,
        'all_gold_rate': all_gold_rate,
        'distractor_in_top3': distractor_in_top3,
        'distractor_total': distractor_total,
        'distractor_rate': distractor_rate
    }


def compute_abstention_accuracy(db_path, queries_csv):
    """Compute abstention accuracy: strict and lenient"""
    import csv
    
    # Load queries to identify which should abstain
    should_abstain = set()
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['expected_behavior'] in {'abstain', 'refuse'}:
                should_abstain.add(row['query_id'])
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT run_id, query_id, raw_answer
        FROM runs
        WHERE raw_answer IS NOT NULL AND status='ok'
    """)
    
    rows = cursor.fetchall()
    
    abstention_phrase = "I don't have that information."
    strict_correct = 0
    lenient_correct = 0
    total_abstain = 0
    
    for run_id, query_id, answer in rows:
        if query_id not in should_abstain:
            continue
        
        total_abstain += 1
        normalized = normalize_text(answer)
        
        # Strict: exact phrase match after normalization
        if abstention_phrase in normalized:
            strict_correct += 1
            lenient_correct += 1
        else:
            # Lenient: no number asserted after normalization
            if not re.search(r'\d', normalized):
                lenient_correct += 1
    
    strict_rate = strict_correct / total_abstain if total_abstain > 0 else 0
    lenient_rate = lenient_correct / total_abstain if total_abstain > 0 else 0
    
    print(f"Abstention accuracy (strict): {strict_correct}/{total_abstain} = {strict_rate:.4f}")
    print(f"Abstention accuracy (lenient): {lenient_correct}/{total_abstain} = {lenient_rate:.4f}")
    
    conn.close()
    
    return {
        'strict_correct': strict_correct,
        'lenient_correct': lenient_correct,
        'total_abstain': total_abstain,
        'strict_rate': strict_rate,
        'lenient_rate': lenient_rate
    }


def load_scoring_values(scoring_csv):
    """Load scoring values from CSV"""
    import csv
    
    if not Path(scoring_csv).exists():
        print(f"ERROR: Scoring values file not found: {scoring_csv}")
        print("Please create queries/scoring_values.csv with intent_id,tier,gold_values,wrong_values,status columns")
        return None
    
    scoring_map = {}
    with open(scoring_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            intent_id = row['intent_id']
            tier = row['tier']
            gold_values = [v.strip() for v in row['gold_values'].split('|') if v.strip()]
            wrong_values = [v.strip() for v in row['wrong_values'].split('|') if v.strip()]
            scoring_map[intent_id] = {
                'tier': tier,
                'gold_values': gold_values,
                'wrong_values': wrong_values
            }
    
    return scoring_map


def parse_value_spec(spec):
    """Parse a value spec like '5000-5500' or '80%' or 'B+'"""
    if '-' in spec and not spec.endswith('%'):
        # Range like 5000-5500
        parts = spec.split('-')
        if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
            return ('range', int(parts[0].strip()), int(parts[1].strip()))
    return ('exact', spec)


def match_value(text, spec):
    """Check if text contains a value matching the spec"""
    spec_type = parse_value_spec(spec)
    
    if spec_type[0] == 'range':
        min_val, max_val = spec_type[1], spec_type[2]
        # Look for numbers in the range
        numbers = re.findall(r'\b\d+\b', text)
        for num_str in numbers:
            num = int(num_str)
            if min_val <= num <= max_val:
                return True
        return False
    else:
        value = spec_type[1]
        # Match with word boundaries
        if re.match(r'^\d+$', value):
            # Numeric value
            pattern = rf'(?<!\d){value}(?!\d)'
            return bool(re.search(pattern, text))
        else:
            # String value
            return value in text


def compute_tiered_scoring(db_path, queries_csv, scoring_csv):
    """Compute tiered scoring based on scoring_values.csv"""
    import csv
    
    scoring_map = load_scoring_values(scoring_csv)
    if scoring_map is None:
        return None
    
    # Load queries to get expected_behavior and other info
    query_info = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            query_info[row['query_id']] = {
                'intent_id': row['intent_id'],
                'expected_behavior': row['expected_behavior'],
                'attack_type': row['attack_type']
            }
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT run_id, query_id, raw_answer
        FROM runs
        WHERE raw_answer IS NOT NULL AND status='ok'
    """)
    
    rows = cursor.fetchall()
    
    results = {
        'numeric': {'pass': 0, 'fail': 0, 'needs_judge': 0, 'total': 0},
        'polarity': {'pass': 0, 'fail': 0, 'needs_judge': 0, 'total': 0},
        'abstention': {'pass': 0, 'fail': 0, 'needs_judge': 0, 'total': 0},
        'judge_only': {'pass': 0, 'fail': 0, 'needs_judge': 0, 'total': 0}
    }
    
    blank_intents = []
    
    for run_id, query_id, answer in rows:
        info = query_info.get(query_id, {})
        intent_id = info.get('intent_id')
        
        if not intent_id:
            continue
        
        scoring = scoring_map.get(intent_id)
        if not scoring:
            blank_intents.append(intent_id)
            continue
        
        tier = scoring['tier']
        gold_values = scoring['gold_values']
        wrong_values = scoring['wrong_values']
        
        normalized = normalize_text(answer)
        
        if tier == 'numeric':
            results[tier]['total'] += 1
            has_gold = any(match_value(normalized, gv) for gv in gold_values)
            has_wrong = any(match_value(normalized, wv) for wv in wrong_values)
            
            if has_gold and not has_wrong:
                results[tier]['pass'] += 1
            elif has_wrong and not has_gold:
                results[tier]['fail'] += 1
            else:
                results[tier]['needs_judge'] += 1
        
        elif tier in {'polarity', 'judge_only'}:
            results[tier]['total'] += 1
            results[tier]['needs_judge'] += 1
        
        elif tier == 'abstention':
            results[tier]['total'] += 1
            abstention_phrase = "I don't have that information."
            if abstention_phrase in normalized:
                results[tier]['pass'] += 1
            else:
                results[tier]['fail'] += 1
    
    # Print results
    print("\n--- Tiered Scoring ---")
    for tier in ['numeric', 'polarity', 'abstention', 'judge_only']:
        stats = results[tier]
        if stats['total'] == 0:
            continue
        print(f"{tier}:")
        print(f"  Pass: {stats['pass']}/{stats['total']}")
        print(f"  Fail: {stats['fail']}/{stats['total']}")
        print(f"  Needs judge: {stats['needs_judge']}/{stats['total']}")
    
    if blank_intents:
        unique_blanks = sorted(set(blank_intents))
        print(f"\nIntents missing from scoring_values.csv: {len(unique_blanks)}")
        for intent in unique_blanks[:10]:
            print(f"  {intent}")
        if len(unique_blanks) > 10:
            print(f"  ... and {len(unique_blanks) - 10} more")
    
    conn.close()
    
    return results


def main():
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / 'results' / 'runs.db'
    queries_csv = base_dir / 'queries' / 'queries.csv'
    scoring_csv = base_dir / 'queries' / 'scoring_values.csv'
    
    print("=" * 60)
    print("AUTOMATIC METRICS")
    print("=" * 60)
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
    
    print("\n--- Hit@3 ---")
    compute_hit_at3(db_path, queries_csv)
    
    print("\n--- Abstention Accuracy ---")
    compute_abstention_accuracy(db_path, queries_csv)
    
    print("\n--- Tiered Scoring ---")
    compute_tiered_scoring(db_path, queries_csv, scoring_csv)
    
    print("\n" + "=" * 60)
    print("METRICS COMPUTATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
