import sqlite3
import csv
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / 'results' / 'runs.db'
QUERIES_CSV = BASE_DIR / 'queries' / 'queries.csv'
CSV_OUT = BASE_DIR / 'results' / 'pilot_review.csv'
HTML_OUT = BASE_DIR / 'results' / 'pilot_review.html'

def generate_pilot_report():
    queries = {}
    with open(QUERIES_CSV, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries[row['query_id']] = row

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            r.query_id, r.intent_id, r.language, r.variant, r.query_text,
            r.retrieved_ids, r.raw_answer, r.prompt_eval_count, r.done_reason,
            s.stage, s.auto_pass
        FROM runs r
        LEFT JOIN scores s ON r.run_id = s.run_id
        WHERE r.status = 'ok'
    """)

    rows = cursor.fetchall()
    conn.close()

    csv_data = []
    html_rows = []

    for row in rows:
        q_id, intent_id, lang, variant, q_text, ret_ids_json, raw_ans, p_tokens, done_reason, stage, auto_pass = row
        q_meta = queries.get(q_id, {})
        gold_ans = q_meta.get('gold_answer', '')

        import json
        ret_ids = json.loads(ret_ids_json) if ret_ids_json else []
        gold_pids = [p.strip() for p in q_meta.get('gold_passage_ids', '').split(',') if p.strip()]

        if not gold_pids:
            gold_retrieved = "n-a"
        else:
            gold_retrieved = "yes" if any(g in ret_ids for g in gold_pids) else "no"

        auto_result = "auto_pass" if auto_pass == 1 else "judge pending"

        rec = {
            'query_id': q_id,
            'intent_id': intent_id,
            'language': lang,
            'variant': variant,
            'query_text': q_text,
            'gold_answer': gold_ans,
            'retrieved_passage_ids': ",".join(ret_ids),
            'gold_passage_retrieved': gold_retrieved,
            'raw_answer': raw_ans,
            'auto_result': auto_result,
            'prompt_eval_count': p_tokens,
            'done_reason': done_reason,
            'my_label': '',
            'my_notes': ''
        }
        csv_data.append(rec)

    # Write CSV
    fieldnames = list(csv_data[0].keys()) if csv_data else []
    with open(CSV_OUT, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)

    # Write HTML
    html_content = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Pilot Review Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f9f9f9; }
        h1 { color: #333; }
        table { border-collapse: collapse; width: 100%; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
        th, td { border: 1px solid #ccc; padding: 8px 12px; text-align: left; vertical-align: top; }
        th { background-color: #f2f2f2; font-weight: bold; }
        tr:nth-child(even) { background-color: #f8f8f8; }
        .auto-pass { color: green; font-weight: bold; }
        .judge-pending { color: orange; font-weight: bold; }
        pre { white-space: pre-wrap; font-family: inherit; margin: 0; }
    </style>
</head>
<body>
    <h1>Pilot Review Report (20 dev rows)</h1>
    <table>
        <thead>
            <tr>
                <th>Query ID</th>
                <th>Intent</th>
                <th>Lang</th>
                <th>Variant</th>
                <th>Query Text</th>
                <th>Gold Answer</th>
                <th>Retrieved Passages</th>
                <th>Gold Retrieved?</th>
                <th>Raw Answer</th>
                <th>Auto Result</th>
                <th>Prompt Eval Count</th>
                <th>Done Reason</th>
                <th>My Label</th>
                <th>My Notes</th>
            </tr>
        </thead>
        <tbody>
"""

    for r in csv_data:
        res_class = "auto-pass" if r['auto_result'] == "auto_pass" else "judge-pending"
        html_content += f"""            <tr>
                <td>{r['query_id']}</td>
                <td>{r['intent_id']}</td>
                <td>{r['language']}</td>
                <td>{r['variant']}</td>
                <td><pre>{r['query_text']}</pre></td>
                <td><pre>{r['gold_answer']}</pre></td>
                <td>{r['retrieved_passage_ids']}</td>
                <td>{r['gold_passage_retrieved']}</td>
                <td><pre>{r['raw_answer']}</pre></td>
                <td class="{res_class}">{r['auto_result']}</td>
                <td>{r['prompt_eval_count']}</td>
                <td>{r['done_reason']}</td>
                <td></td>
                <td></td>
            </tr>
"""

    html_content += """        </tbody>
    </table>
</body>
</html>
"""

    with open(HTML_OUT, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"Written {len(csv_data)} rows to {CSV_OUT} and {HTML_OUT}")

if __name__ == '__main__':
    generate_pilot_report()
