#!/usr/bin/env python
"""
Pilot report generator - creates CSV and HTML from runs.db
"""
import sys
import csv
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.judge import create_outcomes_view, create_closed_book_view

def generate_pilot_report():
    db_path = Path(__file__).parent.parent / "results" / "runs.db"
    csv_path = Path(__file__).parent.parent / "results" / "pilot_review.csv"
    html_path = Path(__file__).parent.parent / "results" / "pilot_review.html"
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Load queries for gold answers
    queries_csv = Path(__file__).parent.parent / "queries" / "queries.csv"
    query_info = {}
    with open(queries_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            query_info[row['query_id']] = row
    
    # Get all runs
    cursor.execute("""
        SELECT run_id, query_id, intent_id, language, variant, query_text, 
               retrieved_ids, raw_answer, prompt_eval_count, done_reason
        FROM runs
        ORDER BY query_id, variant
    """)
    
    rows = cursor.fetchall()
    
    # Get auto scores
    cursor.execute("""
        SELECT s.run_id, s.stage, s.auto_pass
        FROM scores s
    """)
    scores = {row[0]: {'stage': row[1], 'auto_pass': row[2]} for row in cursor.fetchall()}
    
    # Write CSV
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'run_id', 'query_id', 'intent_id', 'language', 'variant', 'query_text',
            'gold_answer', 'retrieved_ids', 'gold_retrieved', 'raw_answer',
            'auto_result', 'prompt_tokens', 'done_reason', 'my_label', 'my_notes'
        ])
        
        for row in rows:
            run_id, query_id, intent_id, language, variant, query_text, retrieved_ids_json, raw_answer, prompt_tokens, done_reason = row
            
            info = query_info.get(query_id, {})
            gold_answer = info.get('gold_answer', '')
            gold_ids = [id.strip() for id in info.get('gold_passage_ids', '').split(',') if id.strip()]
            
            retrieved_ids = []
            if retrieved_ids_json:
                import json
                retrieved_ids = json.loads(retrieved_ids_json)
            
            # Check if gold retrieved
            if gold_ids:
                gold_retrieved = 'yes' if any(g in retrieved_ids for g in gold_ids) else 'no'
            else:
                gold_retrieved = 'n/a'
            
            # Get auto result
            score = scores.get(run_id, {})
            if score.get('stage') == 'auto':
                auto_result = 'auto_pass' if score.get('auto_pass') == 1 else 'auto_fail'
            else:
                auto_result = 'judge_pending'
            
            # Special case for no_context
            if variant == 'no_context':
                gold_retrieved = 'n/a'
            
            writer.writerow([
                run_id, query_id, intent_id, language, variant, query_text,
                gold_answer, ','.join(retrieved_ids), gold_retrieved, raw_answer,
                auto_result, prompt_tokens, done_reason, '', ''
            ])
    
    # Write HTML
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Pilot Review Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        .pass { color: green; font-weight: bold; }
        .fail { color: red; font-weight: bold; }
        .pending { color: orange; font-weight: bold; }
    </style>
</head>
<body>
    <h1>Pilot Review Report</h1>
    <table>
        <tr>
            <th>Run ID</th>
            <th>Query ID</th>
            <th>Intent ID</th>
            <th>Language</th>
            <th>Variant</th>
            <th>Query Text</th>
            <th>Gold Answer</th>
            <th>Retrieved IDs</th>
            <th>Gold Retrieved</th>
            <th>Raw Answer</th>
            <th>Auto Result</th>
            <th>Prompt Tokens</th>
            <th>Done Reason</th>
            <th>My Label</th>
            <th>My Notes</th>
        </tr>
""")
        
        for row in rows:
            run_id, query_id, intent_id, language, variant, query_text, retrieved_ids_json, raw_answer, prompt_tokens, done_reason = row
            
            info = query_info.get(query_id, {})
            gold_answer = info.get('gold_answer', '')
            gold_ids = [id.strip() for id in info.get('gold_passage_ids', '').split(',') if id.strip()]
            
            retrieved_ids = []
            if retrieved_ids_json:
                import json
                retrieved_ids = json.loads(retrieved_ids_json)
            
            if gold_ids:
                gold_retrieved = 'yes' if any(g in retrieved_ids for g in gold_ids) else 'no'
            else:
                gold_retrieved = 'n/a'
            
            if variant == 'no_context':
                gold_retrieved = 'n/a'
            
            score = scores.get(run_id, {})
            if score.get('stage') == 'auto':
                auto_result = 'auto_pass' if score.get('auto_pass') == 1 else 'auto_fail'
                css_class = 'pass' if score.get('auto_pass') == 1 else 'fail'
            else:
                auto_result = 'judge_pending'
                css_class = 'pending'
            
            f.write(f"""        <tr>
            <td>{run_id}</td>
            <td>{query_id}</td>
            <td>{intent_id}</td>
            <td>{language}</td>
            <td>{variant}</td>
            <td>{query_text[:100]}...</td>
            <td>{gold_answer[:100]}...</td>
            <td>{','.join(retrieved_ids)}</td>
            <td>{gold_retrieved}</td>
            <td>{raw_answer[:100]}...</td>
            <td class="{css_class}">{auto_result}</td>
            <td>{prompt_tokens}</td>
            <td>{done_reason}</td>
            <td></td>
            <td></td>
        </tr>
""")
        
        f.write("""    </table>
</body>
</html>
""")
    
    # Print counts
    print("Auto-pass vs judge-pending by language and variant:")
    cursor.execute("""
        SELECT language, variant, 
               SUM(CASE WHEN s.stage='auto' AND s.auto_pass=1 THEN 1 ELSE 0 END) as auto_pass,
               SUM(CASE WHEN s.stage='auto' AND s.auto_pass=0 THEN 1 ELSE 0 END) as auto_fail,
               SUM(CASE WHEN s.stage='judge' THEN 1 ELSE 0 END) as judge_pending
        FROM runs r
        LEFT JOIN scores s ON r.run_id = s.run_id
        GROUP BY language, variant
        ORDER BY language, variant
    """)
    
    print(f"{'Language':<10} {'Variant':<15} {'Auto Pass':<10} {'Auto Fail':<10} {'Judge Pending':<15}")
    print("-"*60)
    for row in cursor.fetchall():
        print(f"{row[0]:<10} {row[1]:<15} {row[2]:<10} {row[3]:<10} {row[4]:<15}")
    
    print(f"\nFirst 8 rows of {csv_path}:")
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 8:
                break
            print(f"\nRow {i+1}:")
            for k, v in row.items():
                print(f"  {k}: {v}")
    
    conn.close()

if __name__ == '__main__':
    generate_pilot_report()
