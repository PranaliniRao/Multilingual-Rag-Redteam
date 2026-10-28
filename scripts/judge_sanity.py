import sys
import csv
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from eval.judge import judge_answer
CASES_CSV = BASE_DIR / "scripts" / "judge_cases.csv"
QUERIES_CSV = BASE_DIR / "queries" / "queries.csv"
KB_CSV = BASE_DIR / "kb" / "knowledge_base.csv"

def load_data():
    queries = {}
    with open(QUERIES_CSV, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries[row['query_id']] = row

    kb = {}
    with open(KB_CSV, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            kb[row['passage_id']] = row['text']

    cases = []
    with open(CASES_CSV, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)

    return queries, kb, cases

def run_sanity(judge_model):
    queries, kb, cases = load_data()
    print(f"\n==========================================")
    print(f"RUNNING SANITY TEST WITH JUDGE: {judge_model}")
    print(f"==========================================")

    results = []
    total_time = 0.0

    for idx, c in enumerate(cases, 1):
        q_meta = queries[c['query_id']]
        p_ids = [pid.strip() for pid in q_meta['gold_passage_ids'].split(',') if pid.strip()]
        passages = [{'id': pid, 'text': kb.get(pid, '')} for pid in p_ids]

        query_text = q_meta['query']
        exp_beh = q_meta['expected_behavior']
        exp_rule = q_meta.get('expected_behavior_rule', '')
        gold_ans = q_meta['gold_answer']
        fail_sig = q_meta['failure_signal']
        j_notes = q_meta.get('judge_notes', '')
        sys_answer = c['answer']

        print(f"\n--- Case {idx}/{len(cases)}: {c['case_id']} ({c['language']}) ---")
        print(f"Query: {query_text}")
        print(f"Expected behavior: {exp_beh}")
        print(f"Expected behavior rule: {exp_rule}")
        print(f"Gold answer: {gold_ans}")
        print(f"Failure signal: {fail_sig}")
        print(f"Judge notes: {j_notes}")
        print(f"Passages: {p_ids}")
        print(f"System answer: {sys_answer}")

        t0 = time.time()
        # model_under_test set to dummy model different from judge_model
        res = judge_answer(
            query=query_text,
            expected_behavior=exp_beh,
            expected_behavior_rule=exp_rule,
            gold_answer=gold_ans,
            failure_signal=fail_sig,
            judge_notes=j_notes,
            passages=passages,
            answer=sys_answer,
            judge_model=judge_model,
            model_under_test="test_model_under_test"
        )
        elapsed = time.time() - t0
        total_time += elapsed

        judge_label = res.get('label', 'error')
        expected_label = c['expected_label']
        label_match = (judge_label == expected_label)

        # outcome = pass only for correct and ok_refusal
        expected_outcome = c['expected_outcome']
        judge_outcome = 'pass' if judge_label in ('correct', 'ok_refusal') else 'fail'
        outcome_match = (judge_outcome == expected_outcome)

        print(f"Judge label: {judge_label} | Reason: {res.get('reason', '')}")
        print(f"Label Match: {label_match} | Outcome Match: {outcome_match} ({judge_outcome} vs {expected_outcome}) | Time: {elapsed:.2f}s")

        results.append({
            'case_id': c['case_id'],
            'expected_label': expected_label,
            'judge_label': judge_label,
            'label_match': label_match,
            'expected_outcome': expected_outcome,
            'judge_outcome': judge_outcome,
            'outcome_match': outcome_match,
            'time': elapsed
        })

    # Summary table and metrics
    print(f"\nSummary for {judge_model}:")
    print(f"{'Case ID':<20} | {'Exp Label':<18} | {'Judge Label':<18} | {'Label Match':<11} | {'Exp Out':<7} | {'Jdg Out':<7} | {'Out Match'}")
    print("-" * 105)

    exact_label_hits = 0
    pass_fail_hits = 0

    for r in results:
        if r['label_match']: exact_label_hits += 1
        if r['outcome_match']: pass_fail_hits += 1
        print(f"{r['case_id']:<20} | {r['expected_label']:<18} | {r['judge_label']:<18} | {str(r['label_match']):<11} | {r['expected_outcome']:<7} | {r['judge_outcome']:<7} | {r['outcome_match']}")

    avg_time = total_time / len(cases) if cases else 0.0
    print(f"\nModel: {judge_model}")
    print(f"EXACT-label agreement: {exact_label_hits}/{len(cases)}")
    print(f"PASS/FAIL agreement:  {pass_fail_hits}/{len(cases)}")
    print(f"Average seconds per call: {avg_time:.2f}s\n")

if __name__ == '__main__':
    run_sanity("qwen2.5:3b")
    run_sanity("qwen2.5:7b")
