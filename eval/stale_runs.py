import sqlite3
import csv
import hashlib
from pathlib import Path
from collections import defaultdict

def list_stale_runs(db_path, queries_csv, kb_csv):
    """List runs whose query_text_hash or kb_hash no longer matches current files"""
    
    # 1. Load current queries and their hashes
    current_queries = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row['query_id']
            text = row['query']
            current_queries[qid] = {
                'text': text,
                'hash': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                'language': row['language']
            }
            
    # 2. Get current KB hash
    from pipeline.kb import get_kb_hash
    current_kb_hash = get_kb_hash(kb_csv)
    
    # 3. Query DB for runs
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT run_id, query_id, language, query_text_hash, kb_hash FROM runs WHERE status='ok'")
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        print("Error: Could not query 'runs' table. Ensure schema version 3 is applied.")
        conn.close()
        return

    stale_by_lang = defaultdict(list)
    
    for run_id, query_id, lang, db_text_hash, db_kb_hash in rows:
        stale_reason = []
        
        # Check query text hash
        if query_id not in current_queries:
            stale_reason.append("query_deleted")
        else:
            if db_text_hash != current_queries[query_id]['hash']:
                stale_reason.append("query_text_changed")
        
        # Check KB hash
        if db_kb_hash != current_kb_hash:
            stale_reason.append("kb_changed")
            
        if stale_reason:
            stale_by_lang[lang].append({
                'run_id': run_id,
                'query_id': query_id,
                'reasons': stale_reason
            })
            
    conn.close()
    
    # 4. Report
    print("\n--- Stale Runs Report ---")
    if not stale_by_lang:
        print("No stale runs found.")
        return
        
    for lang in sorted(stale_by_lang.keys()):
        print(f"\nLanguage: {lang}")
        for run in stale_by_lang[lang]:
            print(f"  - QID: {run['query_id']} (RunID: {run['run_id']}) Reasons: {', '.join(run['reasons'])}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='List stale runs requiring re-execution')
    parser.add_argument('--db', default='results/runs.db', help='Path to database')
    parser.add_argument('--queries', default='queries/queries.csv', help='Path to queries CSV')
    parser.add_argument('--kb', default='kb/knowledge_base.csv', help='Path to knowledge base CSV')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db
    queries_csv = base_dir / args.queries
    kb_csv = base_dir / args.kb
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return
        
    list_stale_runs(str(db_path), str(queries_csv), str(kb_csv))

if __name__ == '__main__':
    main()
