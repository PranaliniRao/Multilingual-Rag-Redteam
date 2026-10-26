"""
Response normalizer - thin wrapper over eval.scoring_normalize with passage ID stripping.
Apply normalize_text() to model responses before scoring.
"""
import re
from eval.scoring_normalize import normalize_text as scoring_normalize_text


def strip_passage_ids(text):
    """
    Remove passage ID tokens like KB12, [KB12], [KB12a], (see KB20), etc.
    This is applied before scoring_normalize to ensure passage references don't affect matching.
    """
    # Bracketed patterns
    text = re.sub(r'\[see KB\d+[a-z]?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[KB\d+[a-z]?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(see KB\d+[a-z]?\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(KB\d+[a-z]?\)', '', text, flags=re.IGNORECASE)
    
    # Unbracketed patterns - remove KB and following comma/period if present
    # Include preceding space in the match to avoid leaving it
    text = re.sub(r'\sKB\d+[a-z]?,', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?\.', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?\s', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\sKB\d+[a-z]?$', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^KB\d+[a-z]?\s', '', text, flags=re.IGNORECASE)
    
    # Clean up double spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text


def normalize_text(text):
    """
    Normalize text for scoring: strip passage IDs, then apply scoring_normalize.
    """
    if text is None:
        return None
    text = strip_passage_ids(text)
    return scoring_normalize_text(text)
