"""Helper functions for handling gold passage IDs."""
from typing import List
import pandas as pd


def gold_ids(row: pd.Series) -> List[str]:
    """
    Extract gold passage IDs from a row, handling NaN and empty strings.
    
    Args:
        row: DataFrame row with gold_passage_ids column
    
    Returns:
        List of gold passage IDs (empty list if none)
    """
    gold_ids_str = row.get('gold_passage_ids', '')
    if pd.isna(gold_ids_str) or not gold_ids_str or str(gold_ids_str).strip() == '':
        return []
    return [id.strip() for id in str(gold_ids_str).split(',') if id.strip()]
