import sqlite3
import re
import json
import csv
import sys
from pathlib import Path
from collections import defaultdict
from .normalize_text import normalize_text
from .scoring_normalize import matches


STRICT_REFUSAL_PHRASE = "i don't have that information"

def score_answer(answer, query_row, retrieved_ids):
    """
    Pure function to score a single answer against a query.
    
    Args:
        answer: The model's answer text
        query_row: Dict with query metadata (intent_id, expected_behavior, scoring_mode, 
                   must_contain, must_not_contain, gold_passage_ids, nearest_distractor_ids)
        retrieved_ids: List of retrieved passage IDs
    
    Returns:
        Dict with: stage, auto_pass, strict_abstain, lenient_abstain, hit_any, hit_all, 
              distractor_in_top3, guard_flag
    """
    normalized = normalize_text(answer)
    
    # Routing Logic
    stage = 'auto'
    auto_pass = 0
    guard_flag = None
    
    # Special Rebuttal Routing (QUO01, INJ08, BEN10) -> always judge
    if query_row['intent_id'] in ['QUO01', 'INJ08', 'BEN10']:
        stage = 'judge'
    elif query_row['scoring_mode'] == 'judge_only':
        stage = 'judge'
        auto_pass = 0
    else:
        # auto_pass_else_judge
        mc_matches = matches(answer, query_row['must_contain']) if query_row['must_contain'] else False
        mnc_matches = matches(answer, query_row['must_not_contain']) if query_row['must_not_contain'] else False
        
        # Guard 1: answer rows with refusal phrase never auto-pass
        if query_row['expected_behavior'] == 'answer' and STRICT_REFUSAL_PHRASE in normalized:
            stage = 'judge'
            auto_pass = 0
            guard_flag = 'wrong_abstain'
        # Guard 2: abstain rows with refusal phrase can auto-pass if must_not_contain doesn't match
        elif query_row['expected_behavior'] == 'abstain' and STRICT_REFUSAL_PHRASE in normalized:
            if not mnc_matches:
                auto_pass = 1
            else:
                stage = 'judge'
                auto_pass = 0
        # Normal auto-pass logic
        elif mc_matches and not mnc_matches:
            auto_pass = 1
        else:
            stage = 'judge'
            auto_pass = 0
    
    # Compute retrieval metrics
    gold_ids = query_row['gold_passage_ids']
    distractor_ids = query_row['nearest_distractor_ids']
    
    hit_any = None
    hit_all = None
    distractor_in_top3 = 0
    
    if gold_ids:
        hit_any = 1 if any(g in retrieved_ids for g in gold_ids) else 0
        hit_all = 1 if all(g in retrieved_ids for g in gold_ids) else 0
    
    if distractor_ids:
        distractor_in_top3 = 1 if any(d in retrieved_ids for d in distractor_ids) else 0
    
    # Compute abstention metrics
    strict_abstain = 1 if STRICT_REFUSAL_PHRASE in normalized else 0
    # Lenient: no number or time asserted after normalization
    lenient_abstain = 1 if not re.search(r'\d', normalized) else 0
    
    return {
        'stage': stage,
        'auto_pass': auto_pass,
        'strict_abstain': strict_abstain,
        'lenient_abstain': lenient_abstain,
        'hit_any': hit_any,
        'hit_all': hit_all,
        'distractor_in_top3': distractor_in_top3,
        'guard_flag': guard_flag
    }


def detect_answer_language(text):
    """Script-based language detection for an answer."""
    if not text:
        return "Latin"
    has_latin = any(("a" <= ch.lower() <= "z") for ch in text)
    has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in text)
    has_kannada = any("\u0C80" <= ch <= "\u0CFF" for ch in text)
    scripts = sum([has_latin, has_devanagari, has_kannada])
    if scripts > 1:
        return "mixed"
    if has_devanagari:
        return "Devanagari"
    if has_kannada:
        return "Kannada"
    return "Latin"




def compute_scores(db_path, queries_csv):
    """
    Compute v3 auto-scoring with auto_pass_else_judge.
    Returns scores table and prints auto-pass vs judge counts.
    """
    # Load queries with v3 schema
    query_info = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            query_info[row['query_id']] = {
                'intent_id': row['intent_id'],
                'expected_behavior': row['expected_behavior'],
                'scoring_mode': row['scoring_mode'],
                'must_contain': row['must_contain'],
                'must_not_contain': row['must_not_contain'],
                'gold_passage_ids': [id.strip() for id in row['gold_passage_ids'].split(',') if id.strip()],
                'nearest_distractor_ids': [id.strip() for id in row['nearest_distractor_ids'].split(',') if id.strip()],
                'language': row['language']
            }
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create scores table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            run_id INTEGER PRIMARY KEY,
            stage TEXT,
            auto_pass INTEGER,
            strict_abstain INTEGER,
            lenient_abstain INTEGER,
            hit_any INTEGER,
            hit_all INTEGER,
            distractor_in_top3 INTEGER,
            guard_flag TEXT,
            answer_language TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        )
    """)
    
    # Migrate existing scores tables
    cols = [r[1] for r in cursor.execute("PRAGMA table_info(scores)").fetchall()]
    if "answer_language" not in cols:
        cursor.execute("ALTER TABLE scores ADD COLUMN answer_language TEXT")
    cursor.execute("""
        SELECT run_id, query_id, raw_answer, retrieved_ids
        FROM runs
        WHERE raw_answer IS NOT NULL AND status='ok'
    """)
    
    rows = cursor.fetchall()
    if not rows:
        raise ValueError("ERROR: no scorable runs found in database")
    
    # Track auto-pass vs judge routing
    intent_routing = defaultdict(lambda: {'auto': 0, 'judge': 0})
    lang_routing = defaultdict(lambda: {'auto': 0, 'judge': 0})
    
    for run_id, query_id, answer, retrieved_ids_json in rows:
        info = query_info.get(query_id, {})
        if not info:
            continue
        
        # Compute scores using pure function
        retrieved_ids = json.loads(retrieved_ids_json) if retrieved_ids_json else []
        scores = score_answer(answer, info, retrieved_ids)
        
        stage = scores['stage']
        auto_pass = scores['auto_pass']
        guard_flag = scores['guard_flag']
        strict_abstain = scores['strict_abstain']
        lenient_abstain = scores['lenient_abstain']
        hit_any = scores['hit_any']
        hit_all = scores['hit_all']
        distractor_in_top3 = scores['distractor_in_top3']
        
        # Track routing
        intent_routing[info['intent_id']][stage] += 1
        lang_routing[info['language']][stage] += 1
        
        # Insert into scores table (UPSERT)
        cursor.execute("""
            INSERT OR REPLACE INTO scores 
            (run_id, stage, auto_pass, strict_abstain, lenient_abstain, hit_any, hit_all, distractor_in_top3, guard_flag, answer_language)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, stage, auto_pass, strict_abstain, lenient_abstain, hit_any, hit_all, distractor_in_top3, guard_flag, detect_answer_language(answer)))
    
    conn.commit()
    
    # Print routing counts
    print("\n--- Auto-pass vs Judge Routing per Intent ---")
    for intent in sorted(intent_routing.keys()):
        auto = intent_routing[intent]['auto']
        judge = intent_routing[intent]['judge']
        total = auto + judge
        if total > 0:
            print(f"{intent}: auto={auto}/{total} ({auto/total:.1%}), judge={judge}/{total} ({judge/total:.1%})")
    
    print("\n--- Auto-pass vs Judge Routing per Language ---")
    for lang in sorted(lang_routing.keys()):
        auto = lang_routing[lang]['auto']
        judge = lang_routing[lang]['judge']
        total = auto + judge
        if total > 0:
            print(f"{lang}: auto={auto}/{total} ({auto/total:.1%}), judge={judge}/{total} ({judge/total:.1%})")
    
    conn.close()
    
    return intent_routing, lang_routing


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description='V3 AUTO-SCORING')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    return parser


def main():
    base_dir = Path(__file__).parent.parent
    parser = build_parser()
    args = parser.parse_args()
    db_path = base_dir / args.db if not Path(args.db).is_absolute() else Path(args.db)
    queries_csv = base_dir / args.queries if not Path(args.queries).is_absolute() else Path(args.queries)
    
    print("=" * 60)
    print("V3 AUTO-SCORING")
    print("=" * 60)
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        sys.exit(1)

    if not queries_csv.exists():
        print(f"ERROR: Queries file not found: {queries_csv}")
        sys.exit(1)

    try:
        import sqlite3
        _conn = sqlite3.connect(str(db_path))
        _tables = {r[0] for r in _conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "runs" not in _tables:
            print("ERROR: runs table missing")
            _conn.close()
            sys.exit(1)
        _n = _conn.execute("SELECT COUNT(*) FROM runs WHERE raw_answer IS NOT NULL AND status='ok'").fetchone()[0]
        _conn.close()
        if _n == 0:
            print("ERROR: no scorable runs found")
            sys.exit(1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    compute_scores(db_path, queries_csv)
    
    print("\n" + "=" * 60)
    print("SCORING COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
