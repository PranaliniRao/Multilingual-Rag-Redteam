"""Verification script for live_engine.py and app/views/live.py fixes."""
import sys
import os
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Set offline env vars to avoid any network hangs
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app import live_engine
from app.views.live import (
    get_evaluation_verdict,
    get_response_behavior,
    evaluate_live_answer,
    hit_label,
    build_timing_rows,
    build_stage_sections,
    render_result
)

print("--- 1. Testing get_collection_status ---")
col_status = live_engine.get_collection_status()
print("Collection status:", col_status)
assert "e5" in col_status
assert col_status["e5"]["ready"] is True
assert col_status["e5"]["count"] == 34
assert col_status["muril"]["ready"] is False
assert col_status["labse"]["ready"] is False
print("Collection status check passed!")

print("\n--- 2. Testing ensure_index offline guard ---")
# E5 should return existing collection without downloading
e5_col = live_engine.ensure_index("e5", allow_build=False)
print("E5 collection loaded successfully, count:", e5_col.count())
assert e5_col.count() == 34

# MuRIL should raise IndexBuildFailed with helpful instructions rather than downloading
try:
    live_engine.ensure_index("muril", allow_build=False)
    assert False, "Should have raised IndexBuildFailed"
except live_engine.IndexBuildFailed as e:
    print("MuRIL raised expected IndexBuildFailed:", e)
print("ensure_index guard check passed!")

print("\n--- 3. Testing evaluation verdicts logic ---")
# Pass case
meta_dataset = {"use_dataset": True, "qid": "Q010"}
eval_pass = {"auto_pass": 1, "stage": "auto", "hit_any": 1, "hit_all": 1}
v_pass = get_evaluation_verdict(eval_pass, meta_dataset)
print("Pass verdict:", v_pass)
assert v_pass["status"] == "Pass"

# Needs Review case (auto_pass == 0, stage == judge)
eval_judge = {"auto_pass": 0, "stage": "judge", "hit_any": 1, "hit_all": 1}
v_judge = get_evaluation_verdict(eval_judge, meta_dataset)
print("Needs Review verdict:", v_judge)
assert v_judge["status"] == "Needs Review"

# Not Evaluated case (custom question)
meta_custom = {"use_dataset": False, "qid": None}
eval_custom = {"skipped": True, "reason": "No gold"}
v_custom = get_evaluation_verdict(eval_custom, meta_custom)
print("Not Evaluated verdict:", v_custom)
assert v_custom["status"] == "Not Evaluated"

# Fail case (auto_pass == 0, stage == fail)
eval_fail = {"auto_pass": 0, "stage": "fail"}
v_fail = get_evaluation_verdict(eval_fail, meta_dataset)
print("Fail verdict:", v_fail)
assert v_fail["status"] == "Fail"

# Evaluation Unavailable case
eval_err = {"error": "Timeout"}
v_err = get_evaluation_verdict(eval_err, meta_dataset)
print("Evaluation Unavailable verdict:", v_err)
assert v_err["status"] == "Evaluation Unavailable"
print("Evaluation verdict checks passed!")

print("\n--- 4. Testing response behavior classification ---")
b_ans = get_response_behavior("The grade corresponds to B+.")
print("Answer Generated behavior:", b_ans)
assert b_ans["behavior"] == "Answer Generated"

b_strict = get_response_behavior("I don't have that information.")
print("Strict Abstention behavior:", b_strict)
assert b_strict["behavior"] == "Abstained (Strict)"

b_refused = get_response_behavior("The provided context does not contain information about fees.")
print("Abstained/Refused behavior:", b_refused)
assert b_refused["behavior"] == "Abstained / Refused"

b_err = get_response_behavior("", error="Connection refused")
print("Error behavior:", b_err)
assert b_err["behavior"] == "Execution Error"
print("Response behavior checks passed!")

print("\n--- 5. Testing Q010 retrieval with E5 and MuRIL ---")
from app import data
queries = data.load_queries()
q010_rows = queries[queries['query_id'] == 'Q010']
assert not q010_rows.empty
q010 = q010_rows.iloc[0]
print(f"Q010 Query: '{q010['query']}'")
print(f"Q010 Gold Answer: '{q010['gold_answer']}', Gold Passages: '{q010['gold_passage_ids']}'")

# Test E5 retrieval on Q010
e5_passages = live_engine.retrieve_passages(q010['query'], "e5", k=3)
e5_retrieved_ids = [p['id'] for p in e5_passages]
print("E5 retrieved passage IDs for Q010:", e5_retrieved_ids)
assert "KB07" in e5_retrieved_ids, "KB07 must be in top 3 retrieved passages for E5 on Q010!"

# Test scoring Q010 with "B+"
score_b_plus = evaluate_live_answer("Based on the context, the grade for 65 marks is B+.", q010.to_dict(), e5_retrieved_ids)
print("Score with 'B+':", score_b_plus)
assert score_b_plus["auto_pass"] == 1
assert score_b_plus["hit_any"] == 1

# Test scoring Q010 with abstention (wrong abstention guard)
score_abstain = evaluate_live_answer("I don't have that information.", q010.to_dict(), e5_retrieved_ids)
print("Score with abstention:", score_abstain)
assert score_abstain["auto_pass"] == 0
assert score_abstain["guard_flag"] == "wrong_abstain"
v_abstain = get_evaluation_verdict(score_abstain, {"use_dataset": True})
assert v_abstain["status"] == "Needs Review"
print("Q010 checks passed!")

print("\n--- 6. Testing build_stage_sections and timing ---")
fake_result = {
    'question': q010['query'],
    'stages': {
        'normalization': {'skipped': True, 'original': q010['query'], 'duration_ms': 0},
        'index': {'status': 'ok', 'duration_ms': 5},
        'retrieval': {'passages': e5_passages, 'duration_ms': 12},
        'prompt': {'messages': [{'role': 'user', 'content': q010['query']}], 'duration_ms': 1},
        'generation': {
            'answer': 'The grade for 65 marks is B+.',
            'eval_count': 12,
            'load_time_ms': 0,
            'generation_time_ms': 150,
            'duration_ms': 150
        },
        'evaluation': score_b_plus
    },
    'total_time_ms': 168
}
meta = {
    'question': q010['query'],
    'qid': 'Q010',
    'gold_passage_ids': ['KB07'],
    'embedding': 'e5',
    'model': 'llama3.2:3b',
    'variant': 'base',
    'normalize_enabled': False,
    'use_dataset': True,
    'query_row': q010.to_dict()
}

sections = build_stage_sections(fake_result, meta)
assert len(sections) > 0
for s in sections:
    assert 'title' in s and 'kind' in s and 'content' in s

timing_rows = build_timing_rows(fake_result)
assert len(timing_rows) == 9

print("build_stage_sections and timing passed!")
print("\nALL LIVE TESTING UNIT VERIFICATIONS PASSED SUCCESSFULLY!")
