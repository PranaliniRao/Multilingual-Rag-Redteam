"""Tests for hit_label pure function."""
from app.views.live import hit_label


def test_hit_label_empty_gold():
    """Test hit_label with empty gold IDs."""
    result = hit_label([], ['KB01', 'KB02', 'KB03'])
    assert result == "not applicable (no gold passage)"


def test_hit_label_gold_hit():
    """Test hit_label when gold is in retrieved IDs."""
    result = hit_label(['KB01'], ['KB01', 'KB02', 'KB03'])
    assert result == "Yes"


def test_hit_label_gold_miss():
    """Test hit_label when gold is not in retrieved IDs."""
    result = hit_label(['KB05'], ['KB01', 'KB02', 'KB03'])
    assert result == "No"
