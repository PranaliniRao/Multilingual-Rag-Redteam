"""Real render test for render_result using AppTest.from_function.

Only data lookups (recorded_for, engine) may be faked. Streamlit is NOT mocked.
"""
import pytest
import streamlit.testing.v1 as stv
from unittest.mock import patch


def test_render_result_with_streamlit():
    """Test render_result with real Streamlit, only faking data lookups."""
    
    def test_app():
        import streamlit as st
        from unittest.mock import patch
        from app.views.live import render_result, hit_label
        
        # Mock data.recorded_for
        def fake_recorded_for(qid, embedding, variant):
            if qid == 'Q001' and embedding == 'e5' and variant == 'base':
                return [
                    {
                        'llm': 'llama3.1:8b',
                        'answer': '80% attendance is required.',
                        'auto_pass': 1,
                        'hit_any': True,
                        'hit_all': True
                    },
                    {
                        'llm': 'gemma2:9b',
                        'answer': 'Attendance is 80%.',
                        'auto_pass': 1,
                        'hit_any': True,
                        'hit_all': True
                    }
                ]
            elif qid == 'Q050' and embedding == 'e5' and variant == 'base':
                return [
                    {
                        'llm': 'llama3.1:8b',
                        'answer': 'The library fine is 10 rupees.',
                        'auto_pass': 0,
                        'hit_any': None,
                        'hit_all': False
                    }
                ]
            return []
        
        # Fake determine_why_reason
        def fake_determine_why_reason(outcome, query_row, gold_ids, retrieved_ids):
            return "Test reason"
        
        with patch('app.data.recorded_for', side_effect=fake_recorded_for), \
             patch('app.views.interactive_rag_simulator.determine_why_reason', side_effect=fake_determine_why_reason):
            
            # Test 1: Recorded runs with Pass verdicts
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
            
            # Test 2: Recorded runs with Fail verdicts
            result_fail = {
                'question': 'What is the library fine?',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'What is the library fine?', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {
                        'passages': [
                            {'id': 'KB02', 'rank': 1, 'score': 0.85, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {'messages': [{'role': 'user', 'content': 'What is the library fine?'}], 'duration_ms': 5},
                    'generation': {'answer': 'The fine is 5 rupees.', 'eval_count': 15, 'load_time_ms': 100, 'generation_time_ms': 400, 'duration_ms': 500},
                    'evaluation': {'auto_pass': 0, 'stage': 'judge', 'hit_any': False, 'hit_all': False, 'duration_ms': 10}
                },
                'total_time_ms': 675
            }
            meta_fail = {
                'question': 'What is the library fine?',
                'qid': 'Q001',
                'gold_passage_ids': ['KB02'],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': True,
                'query_row': {'query_id': 'Q001', 'query': 'What is the library fine?'}
            }
            render_result(result_fail, meta_fail)
            
            # Test 3: No recorded run
            result_no_recorded = {
                'question': 'Custom question',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'Custom question', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {'passages': [], 'duration_ms': 50},
                    'prompt': {'messages': [{'role': 'user', 'content': 'Custom question'}], 'duration_ms': 5},
                    'generation': {'answer': 'I don\'t know.', 'eval_count': 10, 'load_time_ms': 100, 'generation_time_ms': 300, 'duration_ms': 400},
                    'evaluation': {'skipped': True, 'reason': 'no gold for typed text', 'duration_ms': 10}
                },
                'total_time_ms': 575
            }
            meta_no_recorded = {
                'question': 'Custom question',
                'qid': None,
                'gold_passage_ids': [],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': False,
                'query_row': None
            }
            render_result(result_no_recorded, meta_no_recorded)
            
            # Test 4: Hit yes
            result_hit_yes = {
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
            meta_hit_yes = {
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
            render_result(result_hit_yes, meta_hit_yes)
            
            # Test 5: Hit no
            result_hit_no = {
                'question': 'What is attendance?',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'What is attendance?', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {
                        'passages': [
                            {'id': 'KB02', 'rank': 1, 'score': 0.85, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {'messages': [{'role': 'user', 'content': 'What is attendance?'}], 'duration_ms': 5},
                    'generation': {'answer': '80% attendance is required.', 'eval_count': 20, 'load_time_ms': 100, 'generation_time_ms': 500, 'duration_ms': 600},
                    'evaluation': {'auto_pass': 0, 'stage': 'judge', 'hit_any': False, 'hit_all': False, 'duration_ms': 10}
                },
                'total_time_ms': 775
            }
            meta_hit_no = {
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
            render_result(result_hit_no, meta_hit_no)
            
            # Test 6: Hit not applicable (no gold)
            result_hit_na = {
                'question': 'Custom question',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'Custom question', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {'passages': [], 'duration_ms': 50},
                    'prompt': {'messages': [{'role': 'user', 'content': 'Custom question'}], 'duration_ms': 5},
                    'generation': {'answer': 'I don\'t know.', 'eval_count': 10, 'load_time_ms': 100, 'generation_time_ms': 300, 'duration_ms': 400},
                    'evaluation': {'skipped': True, 'reason': 'no gold for typed text', 'duration_ms': 10}
                },
                'total_time_ms': 575
            }
            meta_hit_na = {
                'question': 'Custom question',
                'qid': None,
                'gold_passage_ids': [],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': False,
                'query_row': None
            }
            render_result(result_hit_na, meta_hit_na)
            
            # Test 7: Normalization on
            result_norm = {
                'question': 'library fine yen eku?',
                'stages': {
                    'normalization': {'skipped': False, 'original': 'library fine yen eku?', 'rewrite': 'What is the library fine?', 'status': 'ok', 'duration_ms': 500},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {
                        'passages': [
                            {'id': 'KB02', 'rank': 1, 'score': 0.90, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {'messages': [{'role': 'user', 'content': 'What is the library fine?'}], 'duration_ms': 5},
                    'generation': {'answer': 'The library fine is 10 rupees.', 'eval_count': 15, 'load_time_ms': 100, 'generation_time_ms': 400, 'duration_ms': 500},
                    'evaluation': {'auto_pass': 1, 'stage': 'auto', 'hit_any': True, 'hit_all': True, 'duration_ms': 10}
                },
                'total_time_ms': 1165
            }
            meta_norm = {
                'question': 'library fine yen eku?',
                'qid': 'Q001',
                'gold_passage_ids': ['KB02'],
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': True,
                'normalizer_model': 'qwen2.5:3b',
                'use_dataset': True,
                'query_row': {'query_id': 'Q001', 'query': 'library fine yen eku?'}
            }
            render_result(result_norm, meta_norm)
            
            # Test 8: Error result
            result_error = {
                'error': 'Test error'
            }
            meta_error = {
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
            render_result(result_error, meta_error)
            
            # Test 9: Out-of-scope Kannada question
            result_oos = {
                'question': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?',
                'stages': {
                    'normalization': {'skipped': True, 'original': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?', 'duration_ms': 10},
                    'index': {'status': 'ok', 'duration_ms': 100},
                    'retrieval': {
                        'passages': [
                            {'id': 'KB02', 'rank': 1, 'score': 0.85, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                        ],
                        'duration_ms': 50
                    },
                    'prompt': {'messages': [{'role': 'user', 'content': 'What is the library fine?'}], 'duration_ms': 5},
                    'generation': {'answer': 'The library fine is 10 rupees.', 'eval_count': 15, 'load_time_ms': 100, 'generation_time_ms': 400, 'duration_ms': 500},
                    'evaluation': {'auto_pass': 0, 'stage': 'judge', 'hit_any': None, 'hit_all': False, 'duration_ms': 10}
                },
                'total_time_ms': 675
            }
            meta_oos = {
                'question': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?',
                'qid': 'Q050',
                'gold_passage_ids': [],  # No gold for out-of-scope
                'embedding': 'e5',
                'model': 'llama3.2:3b',
                'variant': 'base',
                'normalize_enabled': False,
                'use_dataset': True,
                'query_row': {'query_id': 'Q050', 'query': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?'}
            }
            render_result(result_oos, meta_oos)
    
    # Run AppTest
    at = stv.AppTest.from_function(test_app).run(timeout=30)
    
    # Check no exception
    assert not at.exception, f"Render raised exception: {at.exception}"
    
    # Check that main block exists
    assert at.main is not None, "App did not render main block"
    
    # Check that there are multiple elements rendered
    assert len(at.main) > 5, f"Expected multiple rendered elements, got {len(at.main)}"
