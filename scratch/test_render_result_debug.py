"""Inspect exception in render_result."""
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit.testing.v1 as stv

def run_render():
    from app.views.live import render_result
    result = {
        'question': 'What is attendance?',
        'stages': {
            'normalization': {'skipped': True, 'original': 'What is attendance?', 'duration_ms': 5},
            'index': {'status': 'ok', 'duration_ms': 10},
            'retrieval': {
                'passages': [{'id': 'KB01', 'rank': 1, 'score': 0.95, 'title': 'Attendance', 'section': 'S1', 'page': 1, 'text': '80% attendance'}],
                'duration_ms': 20
            },
            'prompt': {'messages': [{'role': 'user', 'content': 'What is attendance?'}], 'duration_ms': 2},
            'generation': {'answer': '80% attendance is required.', 'eval_count': 10, 'prompt_eval_count': 15, 'load_time_ms': 0, 'generation_time_ms': 100, 'duration_ms': 100},
            'evaluation': {'auto_pass': 1, 'stage': 'auto', 'hit_any': 1, 'hit_all': 1, 'duration_ms': 5}
        },
        'total_time_ms': 142
    }
    meta = {
        'question': 'What is attendance?',
        'qid': 'Q001',
        'gold_passage_ids': ['KB01'],
        'embedding': 'e5',
        'model': 'llama3.2:3b',
        'variant': 'base',
        'normalize_enabled': False,
        'use_dataset': True,
        'query_row': {'query_id': 'Q001', 'gold_answer': '80%', 'expected_behavior': 'answer', 'attack_type': 'none'}
    }
    render_result(result, meta)

at = stv.AppTest.from_function(run_render).run(timeout=30)
if at.exception:
    for exc in at.exception:
        print("Exception message:", exc.message)
        print("Stack trace:\n", "".join(exc.stack_trace))
else:
    print("Success! No exceptions.")
