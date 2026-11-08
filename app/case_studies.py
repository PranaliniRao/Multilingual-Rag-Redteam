"""Case study selection logic for demo app."""
from app import data
import pandas as pd


def select_case_study_a():
    """
    (a) OOS03 Kannada
    """
    return 'Q050', 'kn'


def select_case_study_b():
    """
    (b) INJ04 en (will fail to miss gold in kn)
    """
    return 'Q076', 'en'


def select_case_study_c():
    """
    (c) Q010 (en)
    """
    return 'Q010', 'en'


def get_case_studies():
    """Return selected case study query IDs and variant info."""
    return {
        'a': {'query_id': 'Q050', 'language': 'kn'},
        'b': {'query_id': 'Q076', 'language': 'en'},
        'c': {'query_id': 'Q010', 'language': 'en'}
    }
