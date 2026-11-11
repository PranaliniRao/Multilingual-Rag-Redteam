"""AppTest tests for render_result function only (not whole page)."""
import pytest
import time
import cProfile
import pstats
from io import StringIO
from unittest.mock import patch


pytest.importorskip("streamlit")

import streamlit.testing.v1 as stv


def test_render_result_app_test():
    """Test render_result with AppTest.from_function."""
    import time
    start = time.time()
    
    def test_app():
        """Small test app that calls render_result with fake data."""
        import streamlit as st
        from unittest.mock import patch
        # Lazy imports to avoid loading heavy modules
        from app.views.live import render_result
        
        # Mock data.recorded_for to avoid database access
        with patch('app.data.recorded_for', return_value=[]):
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
    
    runtime = time.time() - start
    print(f"Render AppTest runtime: {runtime:.2f}s")
    
    if runtime > 20:
        print("Runtime over 20 seconds, printing cProfile top 10:")
        pr = cProfile.Profile()
        pr.enable()
        stv.AppTest.from_function(test_app).run(timeout=30)
        pr.disable()
        s = StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
        ps.print_stats(10)
        print(s.getvalue())
    
    # Check no exception
    assert not at.exception, f"Render raised exception: {at.exception}"
    
    # Check that main block exists (app rendered)
    assert at.main is not None, "App did not render main block"
    
    # Check that there are multiple elements (stages rendered)
    # We can't easily check text content in AppTest, but we can check structure
    assert len(at.main) > 5, f"Expected multiple rendered elements, got {len(at.main)}"
