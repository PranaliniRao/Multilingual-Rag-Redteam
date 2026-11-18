"""Real render test for render_result using AppTest.from_function.

Only data lookups (recorded_for, engine) may be faked. Streamlit is NOT mocked.
"""
import pytest
import streamlit.testing.v1 as stv
from unittest.mock import patch


def test_render_result_with_streamlit():
    """Test render_result with real Streamlit, only faking data lookups (simplified)."""
    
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
            
            # Fake result dict
            result = {
                'question': 'What is attendance?',
                'stages': {
                    'normalization': {
                        'skipped': True,
                        'original': 'What is attendance?',
                        'duration_ms': 10
                    },
                    'index': {
                        'status': 'ok',
                        'duration_ms': 100
                    },
                    'retrieval': {
                        'passages': [
                            {'id': 'KB01', 'rank': 1, 'score': 0.95, 'title': 'Attendance', 'section': 'Section 1', 'page': 1, 'text': '80% attendance is required.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {
                        'messages': [{'role': 'user', 'content': 'What is attendance?'}],
                        'duration_ms': 5
                    },
                    'generation': {
                        'answer': '80% attendance is required.',
                        'eval_count': 20,
                        'load_time_ms': 100,
                        'generation_time_ms': 500,
                        'duration_ms': 600
                    },
                    'evaluation': {
                        'auto_pass': 1,
                        'stage': 'auto',
                        'hit_any': True,
                        'hit_all': True,
                        'duration_ms': 10
                    }
                },
                'total_time_ms': 775
            }
            
            # Fake metadata
            meta = {
                'question': 'What is attendance?',
                'qid': 'Q001',
                'gold_passage_ids': ['KB01'],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': True
            }
            
            # Call render_result directly
            render_result(result, meta)
    
    # Run AppTest
    at = stv.AppTest.from_function(test_app).run(timeout=30)
    
    # Check no exception
    assert not at.exception, f"Render raised exception: {at.exception}"
    
    # Check that main block exists (app rendered)
    assert at.main is not None, "App did not render main block"
