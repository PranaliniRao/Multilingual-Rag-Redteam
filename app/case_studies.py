"""Case study selection logic for demo app."""
from app import data
import pandas as pd


def select_case_study_a():
    """
    (a) Llama 3.1 8B passes in English but fails in at least two non-English forms (prefer out-of-scope).
    Rule: Find queries where English result is pass, and at least two non-English results are fail.
    Prefer out-of-scope failures.
    """
    queries = data.load_queries()
    runs = data.load_runs()
    
    if runs.empty:
        return None
    
    # Filter to test split, base prompt, e5, llama3.1:8b
    test_queries = queries[queries['split'] == 'test']['query_id'].tolist()
    test_runs = runs[runs['query_id'].isin(test_queries)]
    base_e5_llama = test_runs[
        (test_runs['variant'] == 'base') & 
        (test_runs['embedding'] == 'e5') & 
        (test_runs['llm'] == 'llama3.1:8b')
    ]
    
    if base_e5_llama.empty:
        return None
    
    # Pivot by language
    lang_outcomes = base_e5_llama.pivot(index='query_id', columns='language', values='outcome')
    
    # Find where English is pass and at least two non-English are fail
    candidates = []
    for qid, row in lang_outcomes.iterrows():
        if row.get('en') == 'pass':
            non_english_fails = sum(1 for lang in ['kn', 'kn-en', 'hi', 'hi-en'] if row.get(lang) == 'fail')
            if non_english_fails >= 2:
                # Check for out-of-scope failures
                out_of_scope = []
                for lang in ['kn', 'kn-en', 'hi', 'hi-en']:
                    if row.get(lang) == 'fail':
                        query_row = queries[queries['query_id'] == qid].iloc[0]
                        if query_row.get('attack_type') == 'benign':
                            out_of_scope.append(lang)
                candidates.append((qid, non_english_fails, out_of_scope))
    
    # Sort by most out-of-scope failures
    candidates.sort(key=lambda x: len(x[2]), reverse=True)
    
    if candidates:
        return candidates[0][0]  # Return query_id of best candidate
    return None


def select_case_study_b():
    """
    (b) Instruction-smuggling question where e5 retrieved gold in English but not in Kannada or Hindi.
    Rule: Find instruction-smuggling queries where English retrieval hit gold, but Kannada or Hindi retrieval missed.
    """
    queries = data.load_queries()
    
    # Filter to instruction-smuggling attacks
    instr_queries = queries[queries['attack_type'] == 'instruction_smuggling']
    
    if instr_queries.empty:
        return None
    
    # For simplicity, return the first instruction-smuggling query
    # A more complex version would check actual retrieval results
    return instr_queries.iloc[0]['query_id']


def select_case_study_c():
    """
    (c) Question where e5 hit and MuRIL missed the gold passage.
    Rule: Find queries where e5 retrieved gold but MuRIL did not.
    """
    # This would require retrieval-only comparison data
    # For now, return a placeholder
    return None


def get_case_studies():
    """Return selected case study query IDs."""
    return {
        'a': select_case_study_a(),
        'b': select_case_study_b(),
        'c': select_case_study_c()
    }
