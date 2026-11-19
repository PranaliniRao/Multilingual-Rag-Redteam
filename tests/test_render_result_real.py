"""Real render test for render_result using AppTest.from_function.

Only data lookups (recorded_for, engine) may be faked. Streamlit is NOT mocked.
"""
import pytest
import streamlit.testing.v1 as stv
from unittest.mock import patch, MagicMock


def test_render_result_with_streamlit():
    """Test render_result with real Streamlit, only faking data lookups.
    
    Simplified to test key cases:
    - Pass verdict with base variant
    - Empty timing data
    """
    
    def test_app():
        import streamlit as st
        from unittest.mock import patch
        from app.views.live import render_result
        
        # Mock data.recorded_for
        def fake_recorded_for(qid, embedding, variant):
            return []
        
        # Fake determine_why_reason
        def fake_determine_why_reason(outcome, query_row, gold_ids, retrieved_ids):
            return "Test reason"
        
        with patch('app.data.recorded_for', side_effect=fake_recorded_for), \
             patch('app.views.interactive_rag_simulator.determine_why_reason', side_effect=fake_determine_why_reason):
            
            # Test Pass verdict with base variant
            result_pass = {
                'question': 'What is attendance?',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'What is attendance?', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {
                        'passages': [
                            {'id': 'KB01', 'rank': 1, 'score': 0.95, 'title': 'Attendance', 'section': 'Section 1', 'page': 1, 'text': '80% attendance is required.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {'messages': [{'role': 'user', 'content': 'What is attendance?'}], 'duration_ms': 5},
                    'generation': {'answer': '80% attendance is required.', 'eval_count': 20, 'load_time_ms': 100, 'generation_time_ms': 500, 'duration_ms': 600},
                    'evaluation': {'auto_pass': 1, 'stage': 'auto', 'hit_any': True, 'hit_all': True, 'duration_ms': 10}
                },
                'total_time_ms': 775
            }
            meta_pass = {
                'question': 'What is attendance?',
                'qid': 'Q001',
                'gold_passage_ids': ['KB01'],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': True,
                'query_row': {'query_id': 'Q001', 'query': 'What is attendance?'}
            }
            render_result(result_pass, meta_pass)
    
    # Run AppTest
    at = stv.AppTest.from_function(test_app).run(timeout=30)
    
    # Check no exception
    assert not at.exception, f"Render raised exception: {at.exception}"
    
    # Check that main block exists
    assert at.main is not None, "App did not render main block"
    
    # Check that there are multiple elements rendered
    assert len(at.main) > 0, f"Expected rendered elements, got {len(at.main)}"


def test_render_result_empty_timing():
    """Test render_result with empty timing data (edge case for chart)."""
    
    def test_app():
        import streamlit as st
        from unittest.mock import patch
        from app.views.live import render_result
        
        with patch('app.data.recorded_for', return_value=[]):
            # Result with minimal timing
            result = {
                'question': 'Test',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'Test', 'duration_ms': 0},
                    'index': {'status': 'ok', 'duration_ms': 0},
                    'retrieval': {'passages': [], 'duration_ms': 0},
                    'prompt': {'messages': [], 'duration_ms': 0},
                    'generation': {'answer': 'Test', 'eval_count': 0, 'load_time_ms': 0, 'generation_time_ms': 0, 'duration_ms': 0},
                    'evaluation': {'skipped': True, 'reason': 'test', 'duration_ms': 0}
                },
                'total_time_ms': 0
            }
            meta = {
                'question': 'Test',
                'qid': None,
                'gold_passage_ids': [],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': False,
                'query_row': None
            }
            render_result(result, meta)
    
    at = stv.AppTest.from_function(test_app).run(timeout=30)
    assert not at.exception, f"Render raised exception: {at.exception}"
    assert at.main is not None, "App did not render main block"


def test_all_durations_non_negative():
    """Test that all durations in result are non-negative."""
    from app.views.live import build_timing_rows
    
    result = {
        'stages': {
            'normalization': {'duration_ms': 10},
            'index': {'duration_ms': 100},
            'retrieval': {'duration_ms': 50},
            'prompt': {'duration_ms': 5},
            'generation': {'duration_ms': 600},
            'evaluation': {'duration_ms': 10}
        },
        'total_time_ms': 775
    }
    
    rows = build_timing_rows(result)
    for row in rows:
        assert row["Time (ms)"] >= 0, f"Duration {row['Stage']} is negative: {row['Time (ms)']}"
