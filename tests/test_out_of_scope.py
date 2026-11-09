"""Test out-of-scope questions (OOS03) with fake engine."""
import pytest
from app.utils import gold_ids


def test_live_smoke_out_of_scope_fake():
    """Test gold_ids with out-of-scope question."""
    import pandas as pd
    row = pd.Series({
        'query_id': 'Q050',
        'intent_id': 'OOS03',
        'language': 'kn',
        'gold_passage_ids': ''  # Out-of-scope
    })
    gold_ids_list = gold_ids(row)
    assert gold_ids_list == []
    assert len(gold_ids_list) == 0


def test_live_page_out_of_scope():
    """Test live page with out-of-scope question (static check)."""
    from pathlib import Path
    live_file = Path(__file__).parent.parent / "app" / "views" / "live.py"
    source = live_file.read_text()
    
    # Check that live page uses gold_ids helper
    assert "from app.utils import gold_ids" in source or "gold_ids" in source