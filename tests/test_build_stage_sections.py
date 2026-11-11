"""Unit tests for build_stage_sections pure function."""
import pytest
from app.views.live import build_stage_sections


def test_english_answerable_result():
    """Test build_stage_sections with an English answerable result."""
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
    meta = {
        'question': 'What is attendance?',
        'gold_passage_ids': ['KB01'],
        'embedding': 'e5',
        'model': 'llama3.2:3b',
        'variant': 'base',
        'normalize_enabled': False,
        'use_dataset': True
    }
    
    sections = build_stage_sections(result, meta)
    
    assert len(sections) > 0
    for section in sections:
        assert 'title' in section
        assert 'kind' in section
        assert 'content' in section
        assert section['content'], f"Section {section['title']} has empty content"


def test_out_of_scope_kannada_result():
    """Test build_stage_sections with an out-of-scope Kannada result (no gold ids)."""
    result = {
        'question': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?',
        'stages': {
            'normalization': {
                'skipped': True,
                'original': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?',
                'duration_ms': 10
            },
            'index': {
                'status': 'ok',
                'duration_ms': 100
            },
            'retrieval': {
                'passages': [
                    {'id': 'KB02', 'rank': 1, 'score': 0.85, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                ],
                'duration_ms': 50
            },
            'prompt': {
                'messages': [{'role': 'user', 'content': 'What is the library fine?'}],
                'duration_ms': 5
            },
            'generation': {
                'answer': 'The library fine is 10 rupees.',
                'eval_count': 15,
                'load_time_ms': 100,
                'generation_time_ms': 400,
                'duration_ms': 500
            },
            'evaluation': {
                'auto_pass': 0,
                'stage': 'judge',
                'hit_any': False,
                'hit_all': False,
                'duration_ms': 10
            }
        },
        'total_time_ms': 675
    }
    meta = {
        'question': 'ಗ್ರಂಥಾಲಯದ ದಂಡ ಎಷ್ಟು?',
        'gold_passage_ids': [],  # No gold ids for out-of-scope
        'embedding': 'e5',
        'model': 'llama3.2:3b',
        'variant': 'base',
        'normalize_enabled': False,
        'use_dataset': True
    }
    
    sections = build_stage_sections(result, meta)
    
    assert len(sections) > 0
    for section in sections:
        assert 'title' in section
        assert 'kind' in section
        assert 'content' in section
        assert section['content'], f"Section {section['title']} has empty content"


def test_normalized_result():
    """Test build_stage_sections with a normalized result."""
    result = {
        'question': 'library fine yen eku?',
        'stages': {
            'normalization': {
                'skipped': False,
                'original': 'library fine yen eku?',
                'rewrite': 'What is the library fine?',
                'status': 'ok',
                'duration_ms': 500
            },
            'index': {
                'status': 'ok',
                'duration_ms': 100
            },
            'retrieval': {
                'passages': [
                    {'id': 'KB02', 'rank': 1, 'score': 0.90, 'title': 'Fees', 'section': 'Section 2', 'page': 5, 'text': 'Library fine is 10 rupees.'}
                ],
                'duration_ms': 50
            },
            'prompt': {
                'messages': [{'role': 'user', 'content': 'What is the library fine?'}],
                'duration_ms': 5
            },
            'generation': {
                'answer': 'The library fine is 10 rupees.',
                'eval_count': 15,
                'load_time_ms': 100,
                'generation_time_ms': 400,
                'duration_ms': 500
            },
            'evaluation': {
                'auto_pass': 1,
                'stage': 'auto',
                'hit_any': True,
                'hit_all': True,
                'duration_ms': 10
            }
        },
        'total_time_ms': 1165
    }
    meta = {
        'question': 'library fine yen eku?',
        'gold_passage_ids': ['KB02'],
        'embedding': 'e5',
        'model': 'llama3.2:3b',
        'variant': 'base',
        'normalize_enabled': True,
        'normalizer_model': 'qwen2.5:3b',
        'use_dataset': True
    }
    
    sections = build_stage_sections(result, meta)
    
    assert len(sections) > 0
    for section in sections:
        assert 'title' in section
        assert 'kind' in section
        assert 'content' in section
        assert section['content'], f"Section {section['title']} has empty content"


def test_result_with_error():
    """Test build_stage_sections with a result containing an error field."""
    result = {
        'error': 'Ollama is not running'
    }
    meta = {
        'question': 'What is attendance?',
        'gold_passage_ids': ['KB01'],
        'embedding': 'e5',
        'model': 'llama3.2:3b',
        'variant': 'base',
        'normalize_enabled': False,
        'use_dataset': True
    }
    
    sections = build_stage_sections(result, meta)
    
    assert len(sections) > 0
    for section in sections:
        assert 'title' in section
        assert 'kind' in section
        assert 'content' in section
        assert section['content'], f"Section {section['title']} has empty content"
