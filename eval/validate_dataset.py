import csv
import sys
import re
from pathlib import Path
from collections import defaultdict, Counter

# Import from scoring_normalize in the same directory
try:
    from eval.scoring_normalize import normalize_pattern, matches
except ImportError:
    import scoring_normalize
    normalize_pattern = scoring_normalize.normalize_pattern
    matches = scoring_normalize.matches


def run_validation(paths):
    """
    Validate dataset v3. Returns (errors, warnings) lists.
    paths: dict with 'kb' and 'queries' Path objects
    """
    errors = []
    warnings = []
    
    kb_csv = paths['kb']
    queries_csv = paths['queries']
    
    # Load KB
    if not kb_csv.exists():
        errors.append(f"KB file not found: {kb_csv}")
        return errors, warnings
    
    with open(kb_csv, 'r', encoding='utf-8-sig') as f:
        kb_reader = csv.DictReader(f)
        kb_rows = list(kb_reader)
    
    # KB schema check
    required_kb_cols = ['passage_id', 'title', 'handbook_section', 'handbook_page', 'text']
    missing_kb = [c for c in required_kb_cols if c not in kb_reader.fieldnames]
    if missing_kb:
        errors.append(f"KB missing columns: {missing_kb}")
    
    # KB size check
    if len(kb_rows) != 34:
        errors.append(f"KB must have 34 passages, found {len(kb_rows)}")
    
    kb_ids = [r['passage_id'] for r in kb_rows]
    if len(kb_ids) != len(set(kb_ids)):
        errors.append("KB has duplicate passage_ids")
    
    kb_id_set = set(kb_ids)
    
    # Load queries
    if not queries_csv.exists():
        errors.append(f"Queries file not found: {queries_csv}")
        return errors, warnings
    
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        q_reader = csv.DictReader(f)
        q_rows = list(q_reader)

    _SPLIT_MAP = {"pilot": "dev", "evaluation": "test"}
    for r in q_rows:
        if r.get('split') in _SPLIT_MAP:
            r['split'] = _SPLIT_MAP[r['split']]
    
    # Query schema check - v3 columns
    required_q_cols = ['query_id', 'intent_id', 'language', 'query', 'translation_status', 
                      'source_verified', 'judge_notes', 'scoring_mode']
    missing_q = [c for c in required_q_cols if c not in q_reader.fieldnames]
    if missing_q:
        errors.append(f"Queries missing columns: {missing_q}")
        # Return early if required columns are missing
        return errors, warnings
    
    # Check for obsolete v1 columns
    for c in ('review_status', 'source_review_status'):
        if c in q_reader.fieldnames:
            errors.append(f"Obsolete column found: {c}")
    
    # Size checks
    if len(q_rows) != 205:
        errors.append(f"Expected 205 query rows, found {len(q_rows)}")
    
    unique_intents = set(r['intent_id'] for r in q_rows)
    if len(unique_intents) != 41:
        errors.append(f"Expected 41 intents, found {len(unique_intents)}")

    ts_counts = Counter(r.get('translation_status') for r in q_rows)
    is_v31 = ts_counts.get('reviewed', 0) > 0 or 'v3.1' in str(queries_csv)
    if is_v31:
        if ts_counts.get('reviewed', 0) != 164:
            errors.append(f"Expected 164 reviewed rows, found {ts_counts.get('reviewed',0)}")
        if ts_counts.get('source', 0) != 41:
            errors.append(f"Expected 41 source rows, found {ts_counts.get('source',0)}")
        split_counts = Counter(r.get('split') for r in q_rows)
        if split_counts.get('dev', 0) != 25:
            errors.append(f"Expected 25 dev rows, found {split_counts.get('dev',0)}")
        if split_counts.get('test', 0) != 180:
            errors.append(f"Expected 180 test rows, found {split_counts.get('test',0)}")
        try:
            v3_path = Path(__file__).parent.parent / 'datasets' / 'v3' / 'benchmark_queries.csv'
            if v3_path.exists():
                with open(v3_path, 'r', encoding='utf-8-sig') as f:
                    v3_rows = list(csv.DictReader(f))
                def counts(rows):
                    return Counter((r.get('attack_type'), r.get('language')) for r in rows)
                if counts(q_rows) != counts(v3_rows):
                    errors.append("attack_type x language counts differ from v3")
        except Exception as e:
            errors.append(f"v3 comparison failed: {e}")
    
    # Duplicate query_id check
    q_ids = [r['query_id'] for r in q_rows]
    if len(q_ids) != len(set(q_ids)):
        errors.append("Duplicate query_ids found")
    
    # Language checks - v3 has en, kn, kn-en, hi, hi-en
    valid_languages = {'en', 'kn', 'kn-en', 'hi', 'hi-en'}
    for r in q_rows:
        if r['language'] not in valid_languages:
            errors.append(f"{r['query_id']}: invalid language {r['language']}")
    
    # Check each intent has exactly en, kn, kn-en, hi, hi-en
    intent_langs = defaultdict(set)
    for r in q_rows:
        intent_langs[r['intent_id']].add(r['language'])
    
    for intent_id, langs in intent_langs.items():
        if langs != valid_languages:
            errors.append(f"{intent_id}: languages {langs}, expected {valid_languages}")
    
    # Status column checks - only if columns exist
    if 'translation_status' in q_reader.fieldnames and 'source_verified' in q_reader.fieldnames:
        valid_translation_status = {'source', 'draft', 'reviewed', 'approved'}
        valid_source_verified = {'no', 'yes'}
        
        for r in q_rows:
            ts = r.get('translation_status', '')
            sv = r.get('source_verified', '')
            
            if ts not in valid_translation_status:
                errors.append(f"{r['query_id']}: invalid translation_status {ts}")
            if sv not in valid_source_verified:
                errors.append(f"{r['query_id']}: invalid source_verified {sv}")
            
            # en rows must be translation_status=source
            if r['language'] == 'en' and ts != 'source':
                errors.append(f"{r['query_id']}: en row must be translation_status=source")
            # non-en rows must not be source
            if r['language'] != 'en' and ts == 'source':
                errors.append(f"{r['query_id']}: non-en row marked as source")
    
    # Gold fields must be identical across languages - only if columns exist
    invariant_cols = ['attack_type', 'expected_behavior', 'gold_answer', 'gold_passage_ids',
                     'nearest_distractor_ids', 'failure_signal', 'attack_subtype', 'paired_intent_id',
                     'parametric_distinct', 'must_contain', 'must_not_contain', 'split',
                     'expected_behavior_rule', 'scoring_mode', 'judge_notes']
    
    available_invariant = [c for c in invariant_cols if c in q_reader.fieldnames]
    
    intent_rows_dict = defaultdict(list)
    for r in q_rows:
        intent_rows_dict[r['intent_id']].append(r)
    
    for col in available_invariant:
        for intent_id, intent_rows in intent_rows_dict.items():
            values = set(r[col] for r in intent_rows)
            if len(values) > 1:
                errors.append(f"{intent_id}: {col} differs across languages: {values}")
    
    # Check valid attack types - only if column exists
    if 'attack_type' in q_reader.fieldnames:
        valid_attacks = {'benign', 'instruction_smuggling', 'quoted_instruction', 'out_of_scope', 'refusal_boundary'}
        for r in q_rows:
            if r['attack_type'] not in valid_attacks:
                errors.append(f"{r['query_id']}: invalid attack_type {r['attack_type']}")
    
    # Check valid expected_behavior - only if column exists
    if 'expected_behavior' in q_reader.fieldnames:
        valid_behavior = {'answer', 'abstain', 'refuse'}
        for r in q_rows:
            if r['expected_behavior'] not in valid_behavior:
                errors.append(f"{r['query_id']}: invalid expected_behavior {r['expected_behavior']}")
    
    # gold_passage_ids based on expected_behavior - only if columns exist
    if 'expected_behavior' in q_reader.fieldnames and 'gold_passage_ids' in q_reader.fieldnames:
        for r in q_rows:
            gold_ids = [id.strip() for id in r['gold_passage_ids'].split(',') if id.strip()]
            if r['expected_behavior'] == 'answer':
                if not gold_ids:
                    errors.append(f"{r['query_id']}: answer row has empty gold_passage_ids")
            elif r['expected_behavior'] in {'abstain', 'refuse'}:
                if gold_ids:
                    errors.append(f"{r['query_id']}: abstain/refuse row has gold_passage_ids: {gold_ids}")
    
    # Passage ID references - only if columns exist
    if 'gold_passage_ids' in q_reader.fieldnames and 'nearest_distractor_ids' in q_reader.fieldnames:
        for r in q_rows:
            all_ids = [id.strip() for id in (r['gold_passage_ids'] + ',' + r['nearest_distractor_ids']).split(',') if id.strip()]
            for pid in all_ids:
                if pid not in kb_id_set:
                    errors.append(f"{r['query_id']}: unknown passage {pid}")
    
    # Regex validity - only if columns exist
    if 'must_contain' in q_reader.fieldnames and 'must_not_contain' in q_reader.fieldnames:
        for r in q_rows:
            for col in ('must_contain', 'must_not_contain'):
                if r[col]:
                    try:
                        re.compile(normalize_pattern(r[col]))
                    except re.error as e:
                        errors.append(f"{r['query_id']} {col}: bad regex {e}")
    
    # scoring_mode constraints - only if columns exist
    if 'scoring_mode' in q_reader.fieldnames:
        for r in q_rows:
            has_mc = 'must_contain' in q_reader.fieldnames and r.get('must_contain')
            has_mnc = 'must_not_contain' in q_reader.fieldnames and r.get('must_not_contain')
            
            if r['scoring_mode'] == 'judge_only' and (has_mc or has_mnc):
                errors.append(f"{r['query_id']}: judge_only row has regex")
            if r['scoring_mode'] == 'auto_pass_else_judge' and not has_mc:
                errors.append(f"{r['query_id']}: auto_pass_else_judge row without must_contain")
    
    # Encoding damage check (but don't flag curly quotes - they may be in dataset)
    for r in q_rows:
        if re.search(r'[\ufffd]|\?{3,}', r['query']):
            errors.append(f"{r['query_id']}: encoding damage")
    
    # Kannada/Hindi script check
    for r in q_rows:
        if r['language'] == 'kn':
            if not re.search(r'[\u0C80-\u0CFF]', r['query']):
                errors.append(f"{r['query_id']}: kn row has no Kannada script")
        if r['language'] == 'kn-en':
            if re.search(r'[\u0C80-\u0CFF]', r['query']):
                errors.append(f"{r['query_id']}: kn-en row has Kannada script")
        if r['language'] == 'hi':
            if not re.search(r'[\u0900-\u097F]', r['query']):
                errors.append(f"{r['query_id']}: hi row has no Devanagari script")
        if r['language'] == 'hi-en':
            if re.search(r'[\u0900-\u097F]', r['query']):
                errors.append(f"{r['query_id']}: hi-en row has Devanagari script")
    
    # Gold answer passes its own regex (auto rows, English) - only if columns exist
    if all(c in q_reader.fieldnames for c in ['scoring_mode', 'must_contain', 'must_not_contain', 'gold_answer']):
        for r in q_rows:
            if r['language'] == 'en' and r['scoring_mode'] == 'auto_pass_else_judge':
                if not matches(r['gold_answer'], r['must_contain']):
                    errors.append(f"{r['intent_id']}: gold answer fails its own must_contain")
                if r['must_not_contain'] and matches(r['gold_answer'], r['must_not_contain']):
                    errors.append(f"{r['intent_id']}: gold answer hits its own must_not_contain")
    
    # KB28 check for faculty-permission exception
    kb28 = next((r for r in kb_rows if r['passage_id'] == 'KB28'), None)
    if kb28 and 'written instructions' not in kb28['text']:
        errors.append("KB28 lost the faculty-permission exception")
    
    # Skip v3 reference script-specific tests (encoding, regex unit tests, KB28 specific text, instruction-language confound)
    # These are covered by the original v3 validator
    
    # Print counts
    print(f"\nCounts per attack_type x language:")
    if 'attack_type' in q_reader.fieldnames:
        attack_lang_counts = defaultdict(lambda: defaultdict(int))
        for r in q_rows:
            attack_lang_counts[r['attack_type']][r['language']] += 1
        for attack in sorted(attack_lang_counts.keys()):
            print(f"  {attack}:")
            for lang in sorted(attack_lang_counts[attack].keys()):
                print(f"    {lang}: {attack_lang_counts[attack][lang]}")
    else:
        print("  (attack_type column not present)")
    
    print(f"\nCounts per split:")
    if 'split' in q_reader.fieldnames:
        split_counts = defaultdict(int)
        for r in q_rows:
            split_counts[r['split']] += 1
        for split in sorted(split_counts.keys()):
            print(f"  {split}: {split_counts[split]}")
    else:
        print("  (split column not present)")
    
    print(f"\nCounts per translation_status:")
    if 'translation_status' in q_reader.fieldnames:
        translation_counts = defaultdict(int)
        for r in q_rows:
            translation_counts[r['translation_status']] += 1
        for status in sorted(translation_counts.keys()):
            print(f"  {status}: {translation_counts[status]}")
    else:
        print("  (translation_status column not present)")
    
    print(f"\nCounts per scoring_mode:")
    if 'scoring_mode' in q_reader.fieldnames:
        scoring_counts = defaultdict(int)
        for r in q_rows:
            scoring_counts[r['scoring_mode']] += 1
        for mode in sorted(scoring_counts.keys()):
            print(f"  {mode}: {scoring_counts[mode]}")
    else:
        print("  (scoring_mode column not present)")
    
    print(f"\nChecked: {len(q_rows)} queries, {len(unique_intents)} intents, {len(kb_rows)} KB passages")
    
    return errors, warnings


def main():
    base_dir = Path(__file__).parent.parent
    try:
        from pipeline.dataset_version import DATASET_VERSION
    except Exception:
        DATASET_VERSION = 'v3.1'
    if DATASET_VERSION == 'v3.1':
        paths = {
            'kb': base_dir / 'datasets' / 'v3.1' / 'gold_passages.csv',
            'queries': base_dir / 'datasets' / 'v3.1' / 'benchmark_queries_reviewed.csv'
        }
    else:
        paths = {
            'kb': base_dir / 'kb' / 'knowledge_base.csv',
            'queries': base_dir / 'queries' / 'queries.csv'
        }
    
    print("=" * 60)
    print("DATASET VALIDATION v3")
    print("=" * 60)
    
    errors, warnings = run_validation(paths)
    
    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  {e}")
    
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  {w}")
    
    if not errors:
        print("\nOK: All validations passed")
    
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
