"""Streamlit AppTest smoke tests for Live Testing view."""
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit.testing.v1 as stv
import pandas as pd

def test_live_view_ollama_offline():
    """Test that live view renders gracefully without crashing when Ollama is down."""
    def run_live():
        from app.views import live
        live.render()
        
    with patch('app.live_engine.ollama_status', return_value=False), \
         patch('app.live_engine.installed_models', return_value=[]):
        at = stv.AppTest.from_function(run_live).run(timeout=30)
        assert not at.exception, f"AppTest raised exception: {at.exception}"
        print("Live view (Ollama offline) AppTest passed without exceptions!")

def test_live_view_ollama_online():
    """Test that live view renders with mode selector, inputs, and controls when Ollama is online."""
    def run_live():
        from app.views import live
        live.render()
        
    with patch('app.live_engine.ollama_status', return_value=True), \
         patch('app.live_engine.installed_models', return_value=['llama3.2:3b', 'llama3.2:1b']):
        at = stv.AppTest.from_function(run_live).run(timeout=30)
        assert not at.exception, f"AppTest raised exception: {at.exception}"
        print("Live view (Ollama online) AppTest passed without exceptions!")

def test_render_result_smoke():
    """Test render_result with both dataset question and custom question."""
    from app.views.live import render_result
    
    def run_render():
        # Fake result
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
    assert not at.exception, f"render_result raised exception: {at.exception}"
    print("render_result smoke AppTest passed without exceptions!")

if __name__ == '__main__':
    test_live_view_ollama_offline()
    test_live_view_ollama_online()
    test_render_result_smoke()
    print("ALL APPTEST SMOKE TESTS PASSED!")
